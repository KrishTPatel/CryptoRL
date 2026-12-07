"""UTC-aligned complete candles and causal multi-timeframe feature windows."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from old_versions.bitcoin.shared.feature_processor import FEATURES, INDICATOR_HISTORY, FeatureProcessor, _indicators
from old_versions.bitcoin.shared.historical_data import HOUR


FIELDS = ("open", "high", "low", "close", "volume")
CONFIGS = {"Control": (1,), "MT1": (1, 4), "MT2": (1, 24), "MT3": (1, 4, 24)}
DEFAULT_WINDOWS = {1: 24, 4: 24, 24: 5}
PERIODS = {4: 7, 24: 3}


def feature_names(hours):
    if hours == 1:
        return FEATURES
    n = PERIODS[hours]
    return ("return_1bar", f"sma_{n}_relative", f"rsi_{n}", f"volatility_{n}bar", f"relative_volume_{n}bar")


def aggregate(candles, hours, *, as_of=None):
    if hours not in (1, 4, 24):
        raise ValueError("Unsupported timeframe")
    times = candles["timestamp"]
    unit = "s" if pd.api.types.is_numeric_dtype(times) else None
    index = pd.DatetimeIndex(pd.to_datetime(times, utc=True, unit=unit))
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing or not index.equals(index.floor("h")):
        raise ValueError("Expected ordered unique UTC hour opens")
    rows = candles[list(FIELDS)].apply(pd.to_numeric, errors="coerce").set_axis(index)
    valid = np.isfinite(rows).all(axis=1) & rows[list(FIELDS[:-1])].gt(0).all(axis=1) & rows.volume.ge(0)
    valid &= rows.high.ge(rows[["open", "close", "low"]].max(axis=1))
    valid &= rows.low.le(rows[["open", "close"]].min(axis=1))
    if as_of is not None:
        valid &= index + HOUR <= pd.to_datetime(as_of, utc=True)
    selected = rows.loc[valid]
    groups = selected.groupby(selected.index.floor(f"{hours}h"))
    reduced = groups.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return reduced.loc[groups.size().eq(hours)]


def compact_features(rows, hours):
    n = PERIODS[hours]
    close, volume = rows.close, rows.volume
    returns = close / close.shift() - 1
    delta = close.diff()
    up = delta.clip(lower=0).rolling(n).mean()
    down = (-delta.clip(upper=0)).rolling(n).mean()
    return pd.DataFrame(dict(zip(feature_names(hours), (
        returns, close.rolling(n).mean() / close - 1, (up / (up + down)).mask((up + down).eq(0), .5),
        returns.rolling(n).std(ddof=0), volume / volume.shift().rolling(n).mean(),
    ))))


def segments(frame, hours):
    return frame.groupby(frame.index.to_series().diff().ne(hours * HOUR).cumsum(), sort=False)


def indicators(bars, hours, *, full=False):
    compact = hours in PERIODS and not full
    columns = feature_names(hours) if compact else FEATURES
    blocks = [(compact_features(block, hours) if compact else _indicators(block))
              for _, block in segments(bars, hours)
              if len(block) >= (PERIODS[hours] + 1 if compact else INDICATOR_HISTORY)]
    result = pd.concat(blocks) if blocks else pd.DataFrame(columns=columns, index=bars.index[:0])
    result = result.replace([np.inf, -np.inf], np.nan).dropna()
    result.index = result.index + hours * HOUR
    return result


def windows(features, hours, length):
    blocks, indices = [], []
    for _, block in segments(features, hours):
        if len(block) >= length:
            blocks.append(np.lib.stride_tricks.sliding_window_view(
                block.to_numpy(dtype=np.float32), length, axis=0
            ).swapaxes(1, 2).reshape(len(block) - length + 1, -1))
            indices.append(block.index[length - 1:])
    if not blocks:
        return features.index[:0], np.empty((0, length * len(features.columns)), dtype=np.float32)
    return indices[0].append(indices[1:]), np.concatenate(blocks)


def fit_bundle(train, hourly, window_lengths=None):
    lengths = DEFAULT_WINDOWS if window_lengths is None else window_lengths
    if set(lengths) != {1, 4, 24} or any(type(length) is not int or length < 1 for length in lengths.values()):
        raise ValueError("Expected positive window lengths for 1h, 4h and 24h")
    if lengths[1] != hourly.lookback:
        raise ValueError("Hourly window must match its frozen normalizer")
    parameters = {"1": dict(hourly._fitted_parameters())}
    for h in (4, 24):
        features = indicators(aggregate(train, h), h)
        if not len(windows(features, h, lengths[h])[0]):
            raise ValueError(f"Insufficient {h}h training warm-up")
        parameters[str(h)] = {
            "features": list(features.columns), "lookback": lengths[h],
            "mean": features.mean().tolist(),
            "scale": features.std(ddof=0).where(lambda value: value > 1e-12, 1.).tolist(),
            "fit_rows": len(features), "first_fit_available_at": features.index[0].isoformat(),
            "last_fit_available_at": features.index[-1].isoformat(),
        }
    return {"version": 1, "timeframes": parameters}


class MultiTimeframe:
    """Use backward joins at candle close, with a one-bucket freshness bound."""

    requires_ohlcv = True

    def __init__(self, bundle, config="MT3", *, common=False, context=None):
        if bundle["version"] != 1 or config not in CONFIGS:
            raise ValueError("Incompatible multi-timeframe schema")
        self.bundle, self.config, self.common, self.context = bundle, config, common, context
        for h in (1, 4, 24):
            spec = bundle["timeframes"][str(h)]
            names = feature_names(h)
            if (spec["features"] != list(names) or type(spec["lookback"]) is not int or spec["lookback"] < 1
                    or len(spec["mean"]) != len(names) or len(spec["scale"]) != len(names)
                    or not np.isfinite([spec["mean"], spec["scale"]]).all()
                    or min(spec["scale"]) <= 0):
                raise ValueError("Invalid timeframe normalization schema")

    @property
    def schema(self):
        return [{"hours": h, "lookback": self.bundle["timeframes"][str(h)]["lookback"],
                 "features": [f"{h}h:{name}" for name in self.bundle["timeframes"][str(h)]["features"]]}
                for h in CONFIGS[self.config]]

    @property
    def lookback(self):
        return self.bundle["timeframes"]["1"]["lookback"]

    @property
    def required_candles(self):
        # Episode execution spacing uses the hourly lookback, as in V4.
        return INDICATOR_HISTORY + self.lookback - 1

    @property
    def market_size(self):
        return sum(row["lookback"] * len(row["features"]) for row in self.schema)

    def _blocks(self, candles, as_of=None):
        source = candles if self.context is None else pd.concat([self.context, candles], ignore_index=True)
        hours = CONFIGS["MT3"] if self.common else CONFIGS[self.config]
        blocks = {}
        for h in hours:
            bars = aggregate(source, h, as_of=as_of)
            rows = indicators(bars, h)
            spec = self.bundle["timeframes"][str(h)]
            values = (rows - spec["mean"]) / spec["scale"]
            values = values.loc[values.abs().le(np.finfo(np.float32).max).all(axis=1)]
            blocks[h] = windows(values, h, spec["lookback"])
        return blocks

    def observations(self, candles, *, as_of=None):
        if self.context is not None:
            if candles.empty or self.context.timestamp.iloc[-1] >= candles.timestamp.iloc[0]:
                raise ValueError("Historical context must strictly precede the partition")
        blocks = self._blocks(candles, as_of)
        times = blocks[1][0]
        indexes, mask = {}, np.ones(len(times), dtype=bool)
        for h, (available, _) in blocks.items():
            indexes[h] = index = available.get_indexer(times, method="pad") if len(available) else np.full(len(times), -1)
            if len(available):
                mask &= (index >= 0) & ((times - available.take(index)) < h * HOUR)
            else:
                mask[:] = False
        if self.context is not None:
            mask &= times >= pd.Timestamp(candles.timestamp.iloc[0]) + HOUR
        arrays = [blocks[h][1][indexes[h][mask]] for h in CONFIGS[self.config]]
        return times[mask], np.concatenate(arrays, axis=1)

    def latest(self, candles, *, as_of=None):
        cutoff = pd.Timestamp.now(tz="UTC") if as_of is None else pd.to_datetime(as_of, utc=True)
        times, values = self.observations(candles, as_of=cutoff)
        if not len(times) or times[-1] != cutoff.floor("h"):
            raise ValueError("Latest complete observation is unavailable")
        return times[-1], values[-1]

    @classmethod
    def load(cls, path, config, **options):
        return cls(json.loads(Path(path).read_text()), config, **options)

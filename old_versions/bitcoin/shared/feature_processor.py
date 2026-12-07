"""Causal hourly BTC/USD indicators and frozen training normalization."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_training_partition
from old_versions.bitcoin.shared.historical_data import HOUR, _atomic_write


DEFAULT_PARAMETERS = SPLIT_DIR.parent / "feature-normalization.json"
FEATURES = (
    "return_1h", "sma_20_relative", "ema_20_relative", "rsi_14",
    "macd_relative", "macd_signal_relative", "macd_histogram_relative",
    "bollinger_upper_relative", "bollinger_lower_relative",
    "volatility_24h", "relative_volume_24h",
)
SCHEMA_VERSION = 1
EMA_HISTORY_MULTIPLIER = 5
MACD_SLOW = 26
MACD_SIGNAL = 9
INDICATOR_HISTORY = EMA_HISTORY_MULTIPLIER * (MACD_SLOW + MACD_SIGNAL) - 1


def _ema(series, span):
    """Exponentially weight a bounded trailing history of five spans."""
    length = EMA_HISTORY_MULTIPLIER * span
    alpha = 2 / (span + 1)
    weights = (1 - alpha) ** np.arange(length)
    values = np.full(len(series), np.nan)
    if len(series) >= length:
        values[length - 1:] = np.convolve(series.to_numpy(), weights / weights.sum(), mode="valid")
    return pd.Series(values, index=series.index)


def _indicators(segment):
    close, volume = segment["close"], segment["volume"]
    returns = close / close.shift() - 1
    sma = close.rolling(20).mean()
    std = close.rolling(20).std(ddof=0)
    delta = close.diff()
    gains = delta.clip(lower=0).rolling(14).mean()
    losses = (-delta.clip(upper=0)).rolling(14).mean()
    movement = gains + losses
    rsi = (gains / movement).mask(movement.eq(0), 0.5)
    macd = _ema(close, 12) - _ema(close, MACD_SLOW)
    signal = _ema(macd, MACD_SIGNAL)
    return pd.DataFrame({
        "return_1h": returns,
        "sma_20_relative": sma / close - 1,
        "ema_20_relative": _ema(close, 20) / close - 1,
        "rsi_14": rsi,
        "macd_relative": macd / close,
        "macd_signal_relative": signal / close,
        "macd_histogram_relative": (macd - signal) / close,
        "bollinger_upper_relative": (sma + 2 * std) / close - 1,
        "bollinger_lower_relative": (sma - 2 * std) / close - 1,
        "volatility_24h": returns.rolling(24).std(ddof=0),
        "relative_volume_24h": volume / volume.shift().rolling(24).mean(),
    })


def _candles(frame, as_of):
    timestamp = frame["timestamp"]
    unit = "s" if pd.api.types.is_numeric_dtype(timestamp) else None
    times = pd.DatetimeIndex(pd.to_datetime(timestamp, unit=unit, utc=True, errors="raise"))
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("Expected unique chronological candle timestamps")
    if not times.equals(times.floor("h")):
        raise ValueError("Expected hourly UTC candle opens")
    selected = frame[["close", "volume"]].set_axis(times)
    if as_of is not None:
        cutoff = pd.to_datetime(as_of, utc=True)
        if pd.isna(cutoff):
            raise ValueError("Expected a valid as_of time")
        selected = selected.loc[selected.index + HOUR <= cutoff]
    prices = pd.to_numeric(selected["close"], errors="coerce").astype(float)
    volume = pd.to_numeric(selected["volume"], errors="coerce").astype(float)
    valid = np.isfinite(prices) & prices.gt(0) & np.isfinite(volume) & volume.ge(0)
    return pd.DataFrame({"close": prices[valid], "volume": volume[valid]})


def _segments(rows):
    segment_ids = rows.index.to_series().diff().ne(HOUR).cumsum()
    return rows.groupby(segment_ids, sort=False)


class FeatureProcessor:
    """Fit once on training candles and reuse frozen parameters for inference."""

    def __init__(self, lookback=24):
        if type(lookback) is not int or lookback < 1:
            raise ValueError("Lookback must be a positive integer")
        self.lookback = lookback
        self._parameters = None

    @property
    def required_candles(self):
        """Minimum contiguous candles for a fully warmed observation."""
        return INDICATOR_HISTORY + self.lookback - 1

    def indicators(self, candles, *, as_of=None):
        """Return unscaled relative features indexed by availability time in UTC."""
        clean = _candles(candles, as_of)
        blocks = [_indicators(block) for _, block in _segments(clean) if len(block) >= INDICATOR_HISTORY]
        if not blocks:
            return pd.DataFrame(columns=FEATURES, index=pd.DatetimeIndex([], tz="UTC", name="available_at"))
        result = pd.concat(blocks).replace([np.inf, -np.inf], np.nan).dropna()
        result.index = (result.index + HOUR).rename("available_at")
        return result

    def fit(self, training_candles):
        features = self.indicators(training_candles)
        if not any(len(block) >= self.lookback for _, block in _segments(features)):
            raise ValueError(f"Training data needs an observation with at least {self.required_candles} contiguous candles")
        mean = features.mean()
        scale = features.std(ddof=0)
        scale = scale.mask(scale.le(1e-12), 1.0)
        if not np.isfinite([mean, scale]).all():
            raise ValueError("Training feature normalization parameters must be finite")
        self._parameters = {
            "schema_version": SCHEMA_VERSION,
            "lookback": self.lookback,
            "features": list(FEATURES),
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "fit_rows": len(features),
            "first_fit_available_at": features.index[0].isoformat(),
            "last_fit_available_at": features.index[-1].isoformat(),
        }
        return self

    def transform(self, candles, *, as_of=None):
        """Scale each available feature row with the saved training statistics."""
        params = self._fitted_parameters()
        features = self.indicators(candles, as_of=as_of)
        normalized = (features - params["mean"]) / params["scale"]
        limit = np.finfo(np.float32).max
        return normalized.loc[normalized.abs().le(limit).all(axis=1)].astype("float32")

    def observations(self, candles, *, as_of=None):
        """Return (availability timestamps, windows) with shape (n, lookback, features)."""
        features = self.transform(candles, as_of=as_of)
        blocks, times = [], []
        for _, block in _segments(features):
            if len(block) >= self.lookback:
                windows = np.lib.stride_tricks.sliding_window_view(
                    block.to_numpy(), self.lookback, axis=0
                ).swapaxes(1, 2)
                blocks.append(windows)
                times.append(block.index[self.lookback - 1:])
        if not blocks:
            return features.index[:0], np.empty((0, self.lookback, len(FEATURES)), dtype="float32")
        return times[0].append(times[1:]), np.concatenate(blocks)

    def latest(self, candles, *, as_of=None):
        """Return a live window for the latest completed hour, or raise if unavailable."""
        now = pd.Timestamp.now(tz="UTC") if as_of is None else pd.to_datetime(as_of, utc=True)
        window = self.transform(candles, as_of=now).tail(self.lookback)
        end = now.floor("h")
        if (
            len(window) != self.lookback
            or window.index[-1] != end
            or window.index[0] != end - (self.lookback - 1) * HOUR
        ):
            raise ValueError("Latest completed hourly observation is unavailable")
        return end, window.to_numpy()

    def _fitted_parameters(self):
        if self._parameters is None:
            raise ValueError("Fit on training candles or load saved parameters first")
        return self._parameters

    def save(self, path):
        params = self._fitted_parameters()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, lambda stream: print(json.dumps(params, indent=2, allow_nan=False), file=stream))

    @classmethod
    def load(cls, path):
        params = json.loads(Path(path).read_text(encoding="utf-8"))
        if params["schema_version"] != SCHEMA_VERSION or params["features"] != list(FEATURES):
            raise ValueError("Incompatible feature normalization schema")
        mean = np.asarray(params["mean"], dtype=float)
        scale = np.asarray(params["scale"], dtype=float)
        if (
            mean.shape != (len(FEATURES),) or scale.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()
        ):
            raise ValueError("Invalid feature normalization parameters")
        processor = cls(params["lookback"])
        processor._parameters = {**params, "mean": mean.tolist(), "scale": scale.tolist()}
        return processor


def fit_from_split(directory=SPLIT_DIR, *, lookback=24):
    """Fit exclusively on the verified train.csv partition."""
    return FeatureProcessor(lookback).fit(load_training_partition(directory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    parser.add_argument("--lookback", type=int, default=24)
    parser.add_argument("--output", type=Path, default=DEFAULT_PARAMETERS)
    args = parser.parse_args()
    try:
        processor = fit_from_split(args.splits, lookback=args.lookback)
        processor.save(args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Feature processor: {error}\n")
    print(f"Saved training-only normalization to {args.output}")


if __name__ == "__main__":
    main()

"""Date-bounded, split- and distribution-adjusted ETF history."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from cryptorl.paths import ROOT

DEFAULT = ROOT / "runs/etf"
# Original pre-package source bytes registered by the V1 freeze.
FROZEN_FEATURE_SOURCE = Path(__file__).with_name("frozen") / "feature_processor.py.snapshot"
UNIVERSE = ("SPY", "QQQ", "TLT", "GLD")
SPLITS = {"train": ("2010-01-01", "2019-01-01"),
          "development": ("2019-01-01", "2022-01-01"),
          "test": ("2022-01-01", "2026-01-01")}
COLUMNS = ("open", "high", "low", "close", "volume")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_feature_digest():
    """Authenticate the original source and the runnable version's import-only migration."""
    from old_versions.bitcoin.shared import feature_processor

    runnable = Path(feature_processor.__file__).read_bytes()
    original_imports = runnable.replace(
        b"from old_versions.bitcoin.shared.dataset_split import ", b"from dataset_split import ", 1
    ).replace(
        b"from old_versions.bitcoin.shared.historical_data import ", b"from historical_data import ", 1
    )
    if original_imports != FROZEN_FEATURE_SOURCE.read_bytes():
        raise ValueError("Runnable feature processor differs from the frozen source")
    return digest(FROZEN_FEATURE_SOURCE)


def write(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def download(path, symbol):
    if path.exists():
        return
    args = dict(period1=int(pd.Timestamp("2010-01-01", tz="UTC").timestamp()),
                period2=int(pd.Timestamp("2026-01-01", tz="UTC").timestamp()),
                interval="1d", events="div,splits,capitalGains")
    request = Request(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?{urlencode(args)}",
                      headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=30) as response:
                body = json.load(response)
            if len(body["chart"]["result"]) != 1:
                raise ValueError(f"Unexpected Yahoo response for {symbol}")
            write(path, body)
            return
        except OSError as error:
            if attempt == 4 or isinstance(error, HTTPError) and error.code < 500 and error.code != 429:
                raise
            retry = error.headers.get("Retry-After", "") if isinstance(error, HTTPError) else ""
            sleep(max(2**attempt, int(retry) if retry.isdecimal() else 0))


def parse(body, symbol):
    result, = body["chart"]["result"]
    meta = result["meta"]
    if meta["symbol"] != symbol or meta["currency"] != "USD" or meta["instrumentType"] != "ETF":
        raise ValueError(f"Invalid US ETF metadata for {symbol}")
    date = (pd.to_datetime(result["timestamp"], unit="s", utc=True)
            .tz_convert("America/New_York").tz_localize(None).normalize())
    if date.has_duplicates or not date.is_monotonic_increasing:
        raise ValueError(f"Duplicate or unsorted daily sessions for {symbol}")
    quote, = result["indicators"]["quote"]
    frame = pd.DataFrame(quote, index=date)[list(COLUMNS)]
    adjusted, = result["indicators"]["adjclose"]
    # Yahoo's quoted OHLC is split-adjusted. Apply the additional distribution factor to all prices.
    factor = np.asarray(adjusted["adjclose"]) / frame.close
    frame.loc[:, list(COLUMNS[:4])] = frame[list(COLUMNS[:4])].mul(factor, axis=0)
    if not np.isfinite(frame).all().all() or (frame <= 0).any().any():
        raise ValueError(f"Missing or invalid prices or volume for {symbol}")
    if (frame.low > frame[["open", "close"]].min(axis=1)).any() or (
        frame.high < frame[["open", "close"]].max(axis=1)
    ).any():
        raise ValueError(f"Invalid OHLC relationships for {symbol}")
    events = {kind: len(values) for kind, values in result.get("events", {}).items()}
    return frame, events


def acquire(root, universe):
    import exchange_calendars as xc
    if len(set(universe)) != len(universe) or not universe or any(
        not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,11}", symbol) for symbol in universe
    ):
        raise ValueError("Supply distinct US ETF symbols")
    manifest = root / "dataset.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["universe"] != list(universe):
            raise ValueError("Use a separate directory for a different ETF universe")
        for part, spec in previous["partitions"].items():
            if digest(root / f"{part}.csv") != spec["sha256"]:
                raise ValueError(f"{part} data digest mismatch")
        return previous
    cache = root / "source"
    cache.mkdir(parents=True, exist_ok=True)
    calendar = xc.get_calendar("XNYS", start="2010-01-01", end="2025-12-31")
    expected = calendar.sessions.tz_localize(None)
    assets, sources = {}, {}
    for symbol in universe:
        path = cache / f"{symbol}.json"
        download(path, symbol)
        frame, events = parse(json.loads(path.read_text()), symbol)
        missing, extra = expected.difference(frame.index), frame.index.difference(expected)
        if len(missing) or len(extra):
            raise ValueError(f"{symbol} missing sessions {missing.tolist()} or unexpected sessions {extra.tolist()}")
        assets[symbol] = frame
        sources[symbol] = {"sha256": digest(path), "sessions": len(frame), "corporate_actions": events,
                           "missing": 0, "duplicates": 0}
    dataset = pd.concat(assets, axis=1)
    partitions = {}
    for part, (start, end) in SPLITS.items():
        segment = dataset.loc[(dataset.index >= start) & (dataset.index < end)]
        path = root / f"{part}.csv"
        segment.to_csv(path, index_label="session")
        partitions[part] = dict(start=start, end_exclusive=end, rows=len(segment),
                                first=str(segment.index[0].date()), last=str(segment.index[-1].date()),
                                sha256=digest(path))
    report = {"universe": list(universe), "source": "Yahoo Finance chart, adjusted OHLC",
              "calendar": "XNYS", "sources": sources, "partitions": partitions}
    write(manifest, report)
    return report


def load(root, part, *, frozen=False):
    if part not in SPLITS or (part == "test" and not frozen):
        raise ValueError("The ETF test partition is reserved for frozen evaluation")
    manifest = json.loads((root / "dataset.json").read_text())
    spec = manifest["partitions"][part]
    path = root / f"{part}.csv"
    if path.is_symlink() or digest(path) != spec["sha256"]:
        raise ValueError(f"{part} data digest mismatch")
    frame = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
    start, stop = SPLITS[part]
    if (len(frame) != spec["rows"] or not frame.index.is_monotonic_increasing
        or frame.index.has_duplicates or frame.index.min() < pd.Timestamp(start)
        or frame.index.max() >= pd.Timestamp(stop)
        or list(frame.columns) != [(symbol, col) for symbol in manifest["universe"] for col in COLUMNS]):
        raise ValueError("ETF dataset disagrees with split or universe")
    return frame

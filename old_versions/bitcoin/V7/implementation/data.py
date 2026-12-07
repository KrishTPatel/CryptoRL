"""Strictly pre-holdout spot BTC/USD data and expanding chronological folds."""

import csv
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from cryptorl.paths import ROOT

BAR = pd.Timedelta(minutes=5)
COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
DATA = ROOT / "runs/v7"
MANIFEST = ROOT / "docs/dataset-split-manifest.json"


def cutoff():
    return pd.Timestamp(json.loads(MANIFEST.read_text())["partitions"]["test"]["start_utc_inclusive"])


def bounds(start, end):
    start, end = (pd.to_datetime(value, utc=True) for value in (start, end))
    if pd.isna(start) or pd.isna(end) or start >= end or end > cutoff() or any(
        stamp != stamp.floor("5min") for stamp in (start, end)
    ):
        raise ValueError("Require aligned UTC bounds wholly before the reserved period")
    return start, end


def normalize(frame, start, end, *, exclude_zero_volume=False):
    start, end = bounds(start, end)
    unit = "s" if pd.api.types.is_numeric_dtype(frame.timestamp) else None
    times = pd.to_datetime(frame.timestamp, unit=unit, utc=True)
    if times.isna().any() or not times.eq(times.dt.floor("5min")).all():
        raise ValueError("Invalid five-minute candle timestamp")
    if (times + BAR > cutoff()).any():
        raise ValueError("Input contains a candle in the reserved period")
    keep = times.ge(start) & (times + BAR).le(end)
    frame = frame.loc[keep, list(COLUMNS)].copy()
    frame["timestamp"] = times[keep]
    for col in COLUMNS[1:]:
        frame[col] = pd.to_numeric(frame[col])
    if not np.isfinite(frame[list(COLUMNS[1:])]).all().all() or (
        frame.low.le(0) | frame.volume.lt(0) | frame.low.gt(frame[["open", "close"]].min(axis=1))
        | frame.high.lt(frame[["open", "close"]].max(axis=1))
    ).any():
        raise ValueError("Invalid OHLCV candle")
    total = len(frame)
    frame = frame.drop_duplicates().sort_values("timestamp").reset_index(drop=True)
    if frame.timestamp.duplicated().any():
        raise ValueError("Conflicting candles at the same timestamp")
    duplicates = total - len(frame)
    zero_volume = int(frame.volume.eq(0).sum())
    if zero_volume:
        if not exclude_zero_volume:
            raise ValueError("Invalid zero-volume OHLCV candle")
        frame = frame.loc[frame.volume.gt(0)].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No eligible candles returned")
    lengths = frame.groupby(frame.timestamp.diff().ne(BAR).cumsum()).size()
    expected = int((end - start) / BAR)
    report = {"start": start.isoformat(), "end_exclusive": end.isoformat(),
              "first_open": frame.timestamp.iloc[0].isoformat(), "last_open": frame.timestamp.iloc[-1].isoformat(),
              "rows": len(frame), "missing": expected-len(frame), "duplicates": duplicates,
              "source_missing": expected-len(frame)-zero_volume,
              "zero_volume_excluded": zero_volume,
              "segments": len(lengths), "longest_contiguous": int(lengths.max())}
    return frame, report


def _coinbase_page(start, end):
    # The endpoint can include its end timestamp.
    request_end = end - BAR
    request_start = min(start, request_end - BAR)
    params = urlencode({"granularity": 300, "start": request_start.isoformat(),
                        "end": request_end.isoformat()})
    request = Request("https://api.exchange.coinbase.com/products/BTC-USD/candles?" + params,
                      headers={"User-Agent": "CryptoRL-V7"})
    for attempt in range(6):
        try:
            with urlopen(request, timeout=15) as response:
                records = json.load(response)
            break
        except (OSError, HTTPError) as exc:
            if attempt == 5 or isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (408, 429):
                raise
            retry_after = exc.headers.get("Retry-After", "") if isinstance(exc, HTTPError) and exc.headers else ""
            delay = 2 ** attempt
            if retry_after.isdecimal():
                delay = max(delay, int(retry_after))
            elif retry_after:
                try:
                    deadline = parsedate_to_datetime(retry_after)
                    delay = max(delay, (deadline - datetime.now(timezone.utc)).total_seconds())
                except (TypeError, ValueError):
                    pass
            sleep(delay)
    lo, hi = start.timestamp(), end.timestamp()
    reserved = cutoff().timestamp()
    if any(record[0] >= reserved for record in records):
        raise ValueError("Coinbase returned a reserved candle")
    return [(t, o, h, l, c, v) for t, l, h, o, c, v in records if lo <= t < hi]


def coinbase(start, end, cache=None, cached=None):
    start, end = bounds(start, end)
    rows = []
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    if cached is not None:
        cached = cached.assign(timestamp=cached.timestamp.map(lambda stamp: int(stamp.timestamp())))
        cached = {day: part[list(COLUMNS)].values.tolist()
                  for day, part in cached.groupby(cached.timestamp // 86400)}
    while start < end:
        page_end = min(start.normalize() + pd.Timedelta(days=1), end)
        path = None if cache is None else cache / f"{int(start.timestamp())}-{int(page_end.timestamp())}.json"
        if path is not None and path.exists():
            if path.is_symlink():
                raise ValueError("Coinbase checkpoint must be a local regular file")
            checkpoint = json.loads(path.read_text())
            payload = checkpoint["rows"]
            if hashlib.sha256(json.dumps(payload).encode()).hexdigest() != checkpoint["sha256"]:
                raise ValueError(f"Coinbase checkpoint digest mismatch: {path}")
            if any(not start.timestamp() <= row[0] < page_end.timestamp() for row in payload):
                raise ValueError(f"Coinbase checkpoint contains out-of-window rows: {path}")
        else:
            lo, hi = int(start.timestamp()), int(page_end.timestamp())
            existing = [] if cached is None else [
                row for row in cached.get(lo // 86400, []) if lo <= row[0] < hi
            ]
            if len(existing) == (hi - lo) // 300:
                payload = existing
            else:
                payload = _coinbase_page(start, page_end)
                sleep(.12)
            if path is not None:
                checkpoint = {"rows": payload, "sha256": hashlib.sha256(json.dumps(payload).encode()).hexdigest()}
                with NamedTemporaryFile(mode="w", dir=cache, delete=False) as stream:
                    json.dump(checkpoint, stream)
                Path(stream.name).replace(path)
        rows.extend(payload)
        start = page_end
    return pd.DataFrame(rows, columns=COLUMNS)


def kraken(path, start, end):
    start, end = bounds(start, end)
    reserved = cutoff().timestamp()
    path = Path(path).resolve()
    if path.name != "XBTUSD_5.csv":
        raise ValueError("Supply a pre-reserved Kraken XBTUSD_5.csv export")
    rows = []
    with path.open(newline="") as source:
        for stamp, op, high, low, close, volume, _ in csv.reader(source):
            epoch = int(stamp)
            if epoch < end.timestamp() and epoch >= start.timestamp():
                rows.append((epoch, op, high, low, close, volume))
            elif epoch >= reserved:
                raise ValueError("Kraken file includes the reserved period; use a date-bounded export")
    return pd.DataFrame(rows, columns=COLUMNS)


def publish(directory, frame, start, end, source):
    frame, summary = normalize(frame, start, end, exclude_zero_volume=source.startswith("Coinbase Exchange"))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "candles.csv"
    frame.to_csv(path, index=False)
    summary.update(source=source, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
    (directory / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def load(directory):
    summary = json.loads((directory / "dataset.json").read_text())
    bounds(summary["start"], summary["end_exclusive"])
    path = directory / "candles.csv"
    if path.is_symlink():
        raise ValueError("V7 candle cache must be a local regular export")
    if hashlib.sha256(path.read_bytes()).hexdigest() != summary["sha256"]:
        raise ValueError("V7 candle cache digest mismatch")
    frame, _ = normalize(pd.read_csv(path), summary["start"], summary["end_exclusive"])
    return frame, summary


def folds(frame, start, end):
    start, end = bounds(start, end)
    steps = int((end-start)/BAR)
    if steps < 5:
        raise ValueError("Insufficient calendar span for three expanding folds")
    for index in (2, 3, 4):
        middle, stop = (start + (steps * value // 5) * BAR for value in (index, index+1))
        yield (frame[frame.timestamp.lt(middle)].copy(),
               frame[frame.timestamp.ge(middle) & frame.timestamp.lt(stop)].copy(),
               {"train_start": start.isoformat(), "validation_start": middle.isoformat(),
                "validation_end_exclusive": stop.isoformat()})

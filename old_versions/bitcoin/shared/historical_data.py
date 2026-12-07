"""Build and refresh a local cache of Kraken spot BTC/USD hourly candles."""

import argparse
from contextlib import closing
import csv
import io
import json
import re
import sqlite3
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd


MARKET = "Kraken spot BTC/USD"
HOUR = pd.Timedelta(hours=1)
FIELDS = ["timestamp", "open", "high", "low", "close", "volume", "trades"]
CACHE_FIELDS = [*FIELDS, "source"]
PRICES = ["open", "high", "low", "close"]
ARCHIVE_MEMBER = re.compile(r"(?:XBT|BTC)USD_60\.csv", re.IGNORECASE)
REST_URL = "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=60"
CACHE_DIR = Path("data/kraken_btc_usd_1h")


def _utc_hour(value):
    value = pd.Timestamp(value)
    if pd.isna(value):
        raise ValueError("Expected a valid UTC hour")
    value = value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")
    if value != value.floor("h"):
        raise ValueError(f"Expected an hour-aligned timestamp, got {value}")
    return value


def _read_archive_rows(stream):
    rows = list(csv.reader(stream))
    if not rows or any(len(row) != len(FIELDS) for row in rows):
        raise ValueError("Expected seven columns in each headerless Kraken archive row")
    return pd.DataFrame(rows, columns=FIELDS)


def read_archive(path):
    """Read the hourly BTC/USD member of an official ZIP or its extracted CSV."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            members = [
                member for member in archive.infolist()
                if ARCHIVE_MEMBER.fullmatch(Path(member.filename).name)
            ]
            if len(members) != 1:
                raise ValueError(f"{path}: expected exactly one BTC/USD hourly CSV")
            with archive.open(members[0]) as stream:
                rows = _read_archive_rows(io.TextIOWrapper(stream, encoding="utf-8-sig"))
    else:
        if not ARCHIVE_MEMBER.fullmatch(path.name):
            raise ValueError(f"{path}: expected an extracted XBTUSD_60.csv or BTCUSD_60.csv")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = _read_archive_rows(stream)
    return rows.assign(source="archive")


def fetch_recent():
    """Fetch Kraken's bounded REST window and discard its uncommitted last row."""
    with urlopen(REST_URL, timeout=30) as response:
        payload = json.load(response)
    if payload["error"]:
        raise ValueError(f"Kraken OHLC error: {payload['error']}")
    candles = payload["result"]["XXBTZUSD"]
    if not candles or any(len(row) != 8 for row in candles):
        raise ValueError("Unexpected Kraken OHLC response")
    # REST inserts VWAP between close and volume. It is absent from the archive.
    rows = [[*row[:5], *row[6:]] for row in candles[:-1]]
    return pd.DataFrame(rows, columns=FIELDS).assign(source="rest")


def _validated(rows, cutoff, *, epoch):
    rows = rows.loc[:, CACHE_FIELDS].copy()
    timestamps = rows["timestamp"]
    if epoch:
        timestamps = pd.to_numeric(timestamps, errors="raise")
    rows["timestamp"] = pd.to_datetime(
        timestamps, utc=True, unit="s" if epoch else None, errors="raise"
    )
    times = rows["timestamp"]
    if times.isna().any() or not times.eq(times.dt.floor("h")).all():
        raise ValueError("Candle timestamps must align to UTC hours")
    incomplete = int(times.ge(cutoff).sum())
    rows = rows.loc[times.lt(cutoff)].copy()
    rows[[*PRICES, "volume"]] = rows[[*PRICES, "volume"]].astype("float64")
    rows["trades"] = pd.to_numeric(rows["trades"], errors="raise")
    if not np.isfinite(rows[FIELDS[1:]].to_numpy(dtype=float)).all():
        raise ValueError("Candle values must be finite")
    if (
        rows[PRICES].le(0).any().any()
        or rows["low"].gt(rows[["open", "close"]].min(axis=1)).any()
        or rows["high"].lt(rows[["open", "close"]].max(axis=1)).any()
        or rows["volume"].lt(0).any()
        or rows["trades"].le(0).any()
        or rows["trades"].gt(np.iinfo(np.int64).max).any()
        or rows["trades"].mod(1).ne(0).any()
        or not rows["source"].isin(["archive", "rest"]).all()
    ):
        raise ValueError("Invalid candle OHLC bounds, volume, trade count or source")
    rows["trades"] = rows["trades"].astype("int64")
    return rows, incomplete


def _deduplicate(rows, label):
    unique = rows.drop_duplicates(subset=FIELDS)
    conflicts = unique["timestamp"].duplicated(keep=False)
    if conflicts.any():
        timestamp = unique.loc[conflicts, "timestamp"].iloc[0]
        raise ValueError(f"Conflicting {label} candles at {timestamp}")
    return unique


def summarize(rows, start, end):
    """Summarize coverage over [start, end), including gaps at either edge."""
    timestamps = pd.DatetimeIndex(rows["timestamp"])
    missing = pd.date_range(start, end, freq="h", inclusive="left").difference(timestamps)
    gaps = []
    for stamp in missing:
        if gaps and gaps[-1]["end"] == stamp:
            gaps[-1]["end"] += HOUR
            gaps[-1]["hours"] += 1
        else:
            gaps.append({"start": stamp, "end": stamp + HOUR, "hours": 1})
    for gap in gaps:
        gap["start"] = gap["start"].isoformat()
        gap["end"] = gap["end"].isoformat()
    return {
        "market": MARKET,
        "interval": "1h",
        "requested_start_utc": start.isoformat(),
        "requested_end_utc_exclusive": end.isoformat(),
        "first_open_utc": timestamps.min().isoformat() if len(rows) else None,
        "last_open_utc": timestamps.max().isoformat() if len(rows) else None,
        "expected_hours": int((end - start) // HOUR),
        "candles": len(rows),
        "missing_hours": len(missing),
        "coverage_percent": round(100 * len(rows) / ((end - start) // HOUR), 4),
        "gap_ranges": gaps,
        "candles_by_source": rows["source"].value_counts().to_dict(),
        "min_close_usd": float(rows["close"].min()) if len(rows) else None,
        "max_close_usd": float(rows["close"].max()) if len(rows) else None,
    }


def _atomic_write(path, write):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def refresh(cache_dir=CACHE_DIR, *, archives=(), update=False, start=None, end=None, now=None):
    """Merge archive and optional REST data, returning the requested candles and report."""
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.to_datetime(now, utc=True)
    cutoff = _utc_hour(current.floor("h"))
    end = cutoff if end is None else min(_utc_hour(end), cutoff)
    start = end - pd.DateOffset(years=4) if start is None else _utc_hour(start)
    if start >= end:
        raise ValueError("Start must be before the completed-candle end")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Serialize the read/merge/write cycle across processes. SQLite releases
    # this lock on process exit, including after an interrupted update.
    with closing(sqlite3.connect(cache_dir / ".refresh-lock.sqlite", timeout=60)) as lock, lock:
        lock.execute("BEGIN IMMEDIATE")
        return _refresh_cache(cache_dir, list(archives), update, cutoff, start, end)


def _refresh_cache(cache_dir, archives, update, cutoff, start, end):
    cache_path = cache_dir / "candles.csv"
    cached = cache_path.exists()
    if not cached and not archives and not update:
        raise ValueError("No cached data. Supply a Kraken archive with --archive.")

    frames = []
    incomplete = 0
    source_inputs = []
    if archives:
        source_inputs.append(("archive", pd.concat([read_archive(path) for path in archives]), True))
    if cached:
        source_inputs.append(("cache", pd.read_csv(cache_path, dtype=str), False))
    if update:
        source_inputs.append(("rest", fetch_recent(), True))
    duplicates = 0
    for label, rows, epoch in source_inputs:
        validated, discarded = _validated(rows, cutoff, epoch=epoch)
        incomplete += discarded
        unique = _deduplicate(validated, label)
        duplicates += len(validated) - len(unique)
        frames.append(unique)

    # An official archive may revise an earlier REST or cached candle.
    # Existing cache rows take precedence over REST updates for the same hour.
    merged = pd.concat(frames, ignore_index=True)
    rows = merged.drop_duplicates(subset="timestamp", keep="first").sort_values("timestamp")
    if rows.empty:
        raise ValueError("No completed candles available")
    duplicates += len(merged) - len(rows)
    window = rows.loc[rows["timestamp"].ge(start) & rows["timestamp"].lt(end)].reset_index(drop=True)
    report = summarize(window, start, end)
    report["duplicate_timestamp_rows_removed"] = duplicates
    report["incomplete_rows_removed"] = incomplete
    report["rest_uncommitted_rows_excluded"] = int(update)
    if archives or update:
        _atomic_write(cache_path, lambda stream: rows.to_csv(stream, index=False))
    _atomic_write(cache_dir / "summary.json", lambda stream: print(json.dumps(report, indent=2), file=stream))
    return window, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="append", default=[], help="Kraken ZIP or extracted hourly CSV")
    parser.add_argument("--update", action="store_true", help="Merge recent completed candles from Kraken REST")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--output", type=Path, help="Export the requested window as CSV")
    parser.add_argument("--start", help="Inclusive UTC candle open (default: four years before end)")
    parser.add_argument("--end", help="Exclusive UTC candle open (default: current hour)")
    args = parser.parse_args()
    try:
        if args.output and args.output.resolve() in {
            (args.cache_dir / name).resolve()
            for name in ("candles.csv", "summary.json", ".refresh-lock.sqlite")
        }:
            raise ValueError("Export path must differ from the cache and summary paths")
        rows, report = refresh(
            args.cache_dir, archives=args.archive, update=args.update, start=args.start, end=args.end
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(args.output, lambda stream: rows.to_csv(stream, index=False))
    except (OSError, ValueError, TypeError, KeyError, BadZipFile, sqlite3.Error) as stop:
        parser.exit(1, f"Historical data: {stop}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

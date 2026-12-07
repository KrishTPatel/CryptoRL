"""Create immutable chronological splits of an exported hourly BTC/USD dataset."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from old_versions.bitcoin.shared.historical_data import CACHE_FIELDS, HOUR, MARKET


SNAPSHOT = Path("data/kraken_btc_usd_1h/2022-10-to-2026-10.csv")
SPLIT_DIR = SNAPSHOT.parent / "splits"
PARTITIONS = ("train", "validation", "test")


def _read_candles(contents):
    rows = pd.read_csv(BytesIO(contents), dtype=str)
    if list(rows.columns) != CACHE_FIELDS or rows.empty:
        raise ValueError("Expected a nonempty historical pipeline export")
    timestamps = pd.to_datetime(rows["timestamp"], utc=True, errors="raise")
    if (
        timestamps.isna().any()
        or not timestamps.eq(timestamps.dt.floor("h")).all()
        or not timestamps.is_unique
        or not timestamps.is_monotonic_increasing
    ):
        raise ValueError("Candle timestamps must be unique UTC hours in chronological order")
    return rows.assign(timestamp=timestamps)


def _check_existing(output, manifest):
    if json.loads((output / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"{output} already exists with a different split. Use a new output directory.")
    for name in PARTITIONS:
        path = output / f"{name}.csv"
        if sha256(path.read_bytes()).hexdigest() != manifest["partitions"][name]["sha256"]:
            raise ValueError(f"{path} differs from the saved split. Use a new output directory.")


def build_splits(source=SNAPSHOT, output=SPLIT_DIR):
    """Split observed candles at floor(70% × N) and floor(85% × N)."""
    source, output = Path(source), Path(output)
    contents = source.read_bytes()
    rows = _read_candles(contents)
    count = len(rows)
    cuts = [0, count * 70 // 100, count * 85 // 100, count]
    if any(left == right for left, right in zip(cuts, cuts[1:])):
        raise ValueError("At least four candles are required for three nonempty splits")

    manifest = {
        "schema_version": 1,
        "market": MARKET,
        "interval": "1h",
        "source": {"file": source.name, "sha256": sha256(contents).hexdigest(), "rows": count},
        "target_percent": dict(zip(PARTITIONS, (70, 15, 15))),
        "cut_rule": "Observed rows, cumulative floors at 70% and 85%",
        "partitions": {},
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "split"
        staging.mkdir()
        for name, left, right in zip(PARTITIONS, cuts, cuts[1:]):
            subset = rows.iloc[left:right]
            first = subset["timestamp"].iloc[0]
            last = subset["timestamp"].iloc[-1]
            end = rows["timestamp"].iloc[right] if right < count else last + HOUR
            path = staging / f"{name}.csv"
            export = subset.assign(timestamp=subset["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00"))
            export.to_csv(path, index=False, lineterminator="\n")
            manifest["partitions"][name] = {
                "file": path.name,
                "rows": len(subset),
                "start_utc_inclusive": first.isoformat(),
                "end_utc_exclusive": end.isoformat(),
                "last_candle_utc": last.isoformat(),
                "missing_hours": int((end - first) // HOUR) - len(subset),
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        try:
            staging.rename(output)
        except OSError:
            if not output.is_dir():
                raise
            _check_existing(output, manifest)
    return manifest


def _load_partition(directory, manifest, name):
    # Use fixed paths, including when a manifest names a different file.
    contents = (directory / f"{name}.csv").read_bytes()
    spec = manifest["partitions"][name]
    if sha256(contents).hexdigest() != spec["sha256"]:
        raise ValueError(f"{name}.csv does not match the split manifest")
    rows = _read_candles(contents)
    if (
        len(rows) != spec["rows"]
        or rows["timestamp"].iloc[0] != pd.Timestamp(spec["start_utc_inclusive"])
        or rows["timestamp"].iloc[-1] != pd.Timestamp(spec["last_candle_utc"])
        or rows["timestamp"].iloc[-1] >= pd.Timestamp(spec["end_utc_exclusive"])
    ):
        raise ValueError(f"{name}.csv is outside its declared split")
    for field in CACHE_FIELDS[1:-1]:
        rows[field] = pd.to_numeric(rows[field], errors="raise")
    return rows


def load_training_partition(directory=SPLIT_DIR):
    """Load only the verified training partition for fitting."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    train = _load_partition(directory, manifest, "train")
    if pd.Timestamp(manifest["partitions"]["train"]["end_utc_exclusive"]) != pd.Timestamp(
        manifest["partitions"]["validation"]["start_utc_inclusive"]
    ):
        raise ValueError("Training boundary disagrees with the manifest")
    return train


def load_training_data(directory=SPLIT_DIR):
    """Load only train.csv and validation.csv for fitting and model selection."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    train = _load_partition(directory, manifest, "train")
    validation = _load_partition(directory, manifest, "validation")
    if (
        train["timestamp"].iloc[-1] >= validation["timestamp"].iloc[0]
        or pd.Timestamp(manifest["partitions"]["validation"]["end_utc_exclusive"])
        != pd.Timestamp(manifest["partitions"]["test"]["start_utc_inclusive"])
        or pd.Timestamp(manifest["partitions"]["train"]["end_utc_exclusive"])
        != validation["timestamp"].iloc[0]
    ):
        raise ValueError("Split boundaries overlap or disagree with the manifest")
    return train, validation


def load_validation_partition(directory=SPLIT_DIR):
    """Load verified validation candles without opening train.csv or test.csv."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    validation = _load_partition(directory, manifest, "validation")
    specs = manifest["partitions"]
    if (
        pd.Timestamp(specs["train"]["end_utc_exclusive"]) != validation["timestamp"].iloc[0]
        or pd.Timestamp(specs["validation"]["end_utc_exclusive"])
        != pd.Timestamp(specs["test"]["start_utc_inclusive"])
    ):
        raise ValueError("Validation boundaries disagree with the manifest")
    return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SNAPSHOT, help="Fixed historical CSV export")
    parser.add_argument("--output", type=Path, default=SPLIT_DIR, help="Directory for splits and manifest")
    args = parser.parse_args()
    try:
        manifest = build_splits(args.source, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Dataset split: {error}\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

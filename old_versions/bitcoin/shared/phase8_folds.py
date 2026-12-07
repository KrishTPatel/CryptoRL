"""Build deterministic expanding walk-forward folds from the original train partition."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_training_partition
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.historical_data import HOUR, MARKET
from old_versions.bitcoin.V1.trading_env_v1 import CryptoTradingEnvV1


FOLDS = {
    "fold-1": ("2023-07-01", "2023-10-01"),
    "fold-2": ("2024-05-01", "2024-08-01"),
    "fold-3": ("2025-03-01", "2025-06-01"),
}


def prepare_folds(root, splits=SPLIT_DIR, *, ranges=FOLDS):
    candles = load_training_partition(splits)
    source_spec = json.loads((splits / "manifest.json").read_text())["partitions"]["train"]
    parent_end = pd.Timestamp(source_spec["end_utc_exclusive"])
    coverage = {}
    for name, (left, right) in ranges.items():
        start, end = pd.Timestamp(left, tz="UTC"), pd.Timestamp(right, tz="UTC")
        if not candles.timestamp.iloc[0] < start < end <= parent_end:
            raise ValueError("Fold is outside the original training partition")
        train = candles.loc[candles.timestamp.lt(start)]
        validation = candles.loc[candles.timestamp.ge(start) & candles.timestamp.lt(end)]
        if train.empty or validation.empty or validation.timestamp.iloc[0] != start:
            raise ValueError("Fold must begin evaluation on an observed candle")
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {"schema_version": 1, "market": MARKET, "interval": "1h", "source": source_spec,
                    "partitions": {"test": {"start_utc_inclusive": end.isoformat()}}}
        for key, frame, boundary in (("train", train, start), ("validation", validation, end)):
            file = directory / f"{key}.csv"
            contents = frame.to_csv(index=False, lineterminator="\n").encode()
            if file.exists() and file.read_bytes() != contents:
                raise ValueError(f"Existing fold file differs: {file}")
            if not file.exists():
                file.write_bytes(contents)
            manifest["partitions"][key] = {
                "file": file.name, "sha256": sha256(contents).hexdigest(), "rows": len(frame),
                "start_utc_inclusive": frame.timestamp.iloc[0].isoformat(),
                "end_utc_exclusive": boundary.isoformat(),
                "last_candle_utc": frame.timestamp.iloc[-1].isoformat(),
            }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        processor = FeatureProcessor().fit(train)
        parameters = directory / "normalizer.json"
        if not parameters.exists():
            processor.save(parameters)
        else:
            loaded = FeatureProcessor.load(parameters)
            if loaded._fitted_parameters() != processor._fitted_parameters():
                raise ValueError("Fold normalizer differs")
        env = CryptoTradingEnvV1(validation, processor, mode="validation", episode_steps=720)
        actual = pd.DatetimeIndex(validation.timestamp)
        coverage[name] = {
            **manifest["partitions"], "normalization_sha256": sha256(parameters.read_bytes()).hexdigest(),
            "normalization_fit_last_close": processor._fitted_parameters()["last_fit_available_at"],
            "evaluation_windows": [{"start": stamp.isoformat(), "end": (stamp + 720 * HOUR).isoformat()}
                                   for stamp in env.evaluation_starts()],
            "evaluation_missing": pd.date_range(start, end, freq="h", inclusive="left").difference(actual).astype(str).tolist(),
            "training_missing": pd.date_range(train.timestamp.iloc[0], start, freq="h", inclusive="left")
                                  .difference(pd.DatetimeIndex(train.timestamp)).astype(str).tolist(),
        }
    (root / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    return coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare_folds(args.output)

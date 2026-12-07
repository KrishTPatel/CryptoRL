"""Fit fresh final checkpoints exclusively on pre-test rows and freeze their identities."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path

import pandas as pd

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_training_data
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.phase11.implementation.protocol import ROOT, ROLES, SEAL, SEEDS, config, digest, read, rules, validate
from old_versions.bitcoin.V1.train_ppo import _write_json, train


def combined_training(splits):
    training, validation = load_training_data(splits)
    return pd.concat([training, validation], ignore_index=True)


def run(job):
    root, splits, role, seed, resume = job
    directory = root / "final" / role / f"seed-{seed}"
    summary = train(config(role, seed), directory, splits=splits, parameters=root / "training-normalizer.json",
                    resume=resume, final_only=True)
    if summary["actual_timesteps"] != 8448 or summary["simulated_market_hours"] != 101376:
        raise RuntimeError("Final budget differs from registration")
    row = {"role": role, "seed": seed, "training": summary}
    for name, file in (("checkpoint", "final.zip"), ("normalizer", "feature-normalization.json"),
                       ("metadata", "metadata.json")):
        path = directory / file
        row[name] = path.relative_to(root).as_posix()
        row[f"{name}_sha256"] = digest(path)
    print(f"Final {role} seed {seed}: {summary['duration_seconds']:.2f}s", flush=True)
    return row


def prepare(root, splits, jobs, resume):
    root.mkdir(parents=True, exist_ok=True)
    protocol_path = root / SEAL
    if protocol_path.exists():
        raise FileExistsError("Evaluation protocol already sealed; use a separate root")
    registration = root / "registration.json"
    manifest = read(splits / "manifest.json")
    spec = rules()
    spec.update(partitions=manifest["partitions"], manifest_sha256=digest(splits / "manifest.json"),
                final_training_rows=manifest["partitions"]["train"]["rows"] + manifest["partitions"]["validation"]["rows"])
    if registration.exists() and read(registration) != spec:
        raise ValueError("Final training registration differs")
    _write_json(registration, spec)
    frame = combined_training(splits)
    normalizer = root / "training-normalizer.json"
    fitted = FeatureProcessor().fit(frame)
    if normalizer.exists() and read(normalizer) != fitted._fitted_parameters():
        raise ValueError("Existing final normalizer differs")
    if not normalizer.exists():
        fitted.save(normalizer)
    spec["training_start_utc"] = frame.timestamp.iloc[0].isoformat()
    spec["training_end_exclusive_utc"] = manifest["partitions"]["validation"]["end_utc_exclusive"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        spec["models"] = list(pool.map(run, [(root, splits, role, seed, resume)
                                             for role, seed in itertools.product(ROLES, SEEDS)]))
    validate(spec)
    _write_json(protocol_path, spec)
    (root / "protocol.sha256").write_text(digest(protocol_path) + "\n")
    print(f"Sealed {protocol_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    prepare(args.root, args.splits, args.jobs, args.resume)


if __name__ == "__main__":
    main()

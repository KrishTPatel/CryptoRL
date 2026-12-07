"""Phase 9 controlled ablation with matched starts and a causal fixed schedule."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
import torch

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_training_data
from old_versions.bitcoin.shared.feature_processor import DEFAULT_PARAMETERS, FeatureProcessor
from old_versions.bitcoin.shared.multitimeframe import CONFIGS, PERIODS, MultiTimeframe, aggregate, fit_bundle, indicators, segments, windows
from old_versions.bitcoin.shared.phase8_folds import FOLDS, prepare_folds
from old_versions.bitcoin.shared.phase8_metrics import metrics, policy_episode
from old_versions.bitcoin.V1.run_ppo_experiments import SEEDS
from old_versions.bitcoin.V4.run_ppo_v4 import ROOT as V4_ROOT, Spec, config_for
from old_versions.bitcoin.V4.trading_env_v4 import CryptoTradingEnvV4
from old_versions.bitcoin.V1.train_ppo import _write_json, train


ROOT = Path("models/ppo_v5/phase9")
V4 = Spec(1., 12, .999, .01)
POLICY = {
    "configurations": list(CONFIGS), "seeds": list(SEEDS), "folds": list(FOLDS),
    "selection": "Highest mean final net return across nine seed-fold cells. Exact ties prefer Control, MT1, MT2, MT3.",
    "secondary": "All four configurations and all three original-validation seeds, frozen after development selection.",
    "budget_hours": 101376, "training_episode_hours": 1440, "evaluation_episode_hours": 720,
    "schema_revision": "Compact 4h periods of seven bars and daily periods of three bars, to retain all Phase 8 evaluation windows after missing-bucket resets. No model was trained on the rejected schema.",
    "comparison": "Intersection of fully warmed MT3 hours for training and validation; exact eligible Phase 8 evaluation starts.",
}


def config_for_v5(seed, smoke=False):
    return replace(config_for(V4, seed, hours=2304 if smoke else 101376), environment_version="v5")


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    protocol = root / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != POLICY:
        raise ValueError("Saved V5 experiment protocol differs")
    prepare_folds(root / "folds")
    old = json.loads((V4_ROOT / "analysis/experiment_summary.json").read_text())
    report = {}
    for partition in (*FOLDS, "original"):
        directory = root / "inputs" / partition
        directory.mkdir(parents=True, exist_ok=True)
        splits, normalizer = sources(root, partition)
        training, validation = load_training_data(splits)
        hourly = FeatureProcessor.load(normalizer)
        bundle = fit_bundle(training, hourly)
        bundle_path = directory / "normalizer.json"
        if bundle_path.exists() and json.loads(bundle_path.read_text()) != bundle:
            raise ValueError(f"Different normalizer already exists at {bundle_path}")
        _write_json(bundle_path, bundle)
        processor = MultiTimeframe(bundle, "MT3", common=True)
        train_env = CryptoTradingEnvV4(training, processor, decision_hours=12)
        eval_env = CryptoTradingEnvV4(validation, MultiTimeframe(bundle, "MT3", common=True, context=training),
                                      mode="validation", episode_steps=720, decision_hours=12)
        if partition == "original":
            sample = next(item for item in old["runs"] if item["partition"] == "original")
            schedule = [row["start_utc"] for row in sample["final"]["episodes"]]
        else:
            schedule = [row["start"] for row in old["coverage"][partition]["evaluation_windows"]]
        if not set(pd.to_datetime(schedule, utc=True)) <= set(eval_env._times[eval_env._starts]):
            raise ValueError(f"{partition}: revised schema cannot retain the Phase 8 evaluation schedule")
        views = {}
        for name, frame in (("train", training), ("validation", validation)):
            counts = {}
            complete_prefix = frame if name == "train" else pd.concat([training, frame], ignore_index=True)
            for h in (1, 4, 24):
                bars = aggregate(frame, h)
                stamp = frame.timestamp
                expected = len(pd.date_range(stamp.iloc[0].floor(f"{h}h"), stamp.iloc[-1].floor(f"{h}h"), freq=f"{h}h"))
                items = indicators(aggregate(complete_prefix, h), h)
                ends, _ = windows(items, h, bundle["timeframes"][str(h)]["lookback"])
                row = {
                    "valid_candles": len(bars), "incomplete_or_missing": expected - len(bars),
                    "segments": [len(block) for _, block in segments(bars, h)],
                    "indicator_warmup_bars": PERIODS[h] + 1 if h in PERIODS else 174,
                    "lookback": bundle["timeframes"][str(h)]["lookback"],
                    "fully_warmed_windows_in_partition": int((ends > stamp.iloc[0]).sum()),
                }
                if h in PERIODS:
                    full = indicators(aggregate(complete_prefix, h), h, full=True)
                    full_ends, _ = windows(full, h, 24)
                    row["full_11_feature_windows_in_partition"] = int((full_ends > stamp.iloc[0]).sum())
                counts[str(h)] = row
            views[name] = counts
        report[partition] = {"coverage": views, "train_common_observations": len(train_env._times),
                             "train_common_starts": len(train_env._starts),
                             "validation_common_observations": len(eval_env._times),
                             "schedule": schedule,
                             "training_end": validation.timestamp.iloc[0].isoformat(),
                             "normalization_sha256": sha256(bundle_path.read_bytes()).hexdigest()}
    _write_json(root / "feasibility.json", report)
    _write_json(protocol, POLICY)
    return report


def sources(root, partition):
    if partition == "original":
        return SPLIT_DIR, DEFAULT_PARAMETERS
    splits = root / "folds" / partition
    return splits, splits / "normalizer.json"


def setup(root, partition, name, *, parameters=None):
    splits, _ = sources(root, partition)
    training, validation = load_training_data(splits)
    bundle = parameters or root / "inputs" / partition / "normalizer.json"
    processor = MultiTimeframe.load(bundle, name, common=True, context=training)
    settings = {"decision_hours": 12, "hourly_gamma": .999, "episode_steps": 720,
                "reward_config": {"lambda_turnover": 1., "lambda_drawdown": 0.}}
    env = CryptoTradingEnvV4(validation, processor, mode="validation", **settings)
    schedule = json.loads((root / "feasibility.json").read_text())[partition]["schedule"]
    env._evaluation_schedule = tuple(pd.to_datetime(schedule, utc=True))
    return env, processor, validation, settings


def load_model(directory, label, env, processor):
    path = directory / "feature-normalization.json"
    metadata = json.loads((directory / "metadata.json").read_text())
    model = PPO.load(directory / f"{label}.zip", env=env, device="cpu")
    signature = getattr(model, "reward_experiment_signature", None)
    keys = ("feature_schema", "normalization_sha256", "feature_configuration", "common_coverage", "evaluation_schedule",
            "environment", "environment_version", "reward_configuration")
    if (metadata["model_version"] != "ppo_v5" or signature != {key: metadata[key] for key in keys}
            or signature["feature_schema"] != processor.schema
            or signature["feature_configuration"] != processor.config
            or signature["common_coverage"] != processor.common
            or signature["evaluation_schedule"] != [stamp.isoformat() for stamp in env.evaluation_starts()]
            or sha256(path.read_bytes()).hexdigest() != signature["normalization_sha256"]
            or sha256((json.dumps(processor.bundle, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
               != signature["normalization_sha256"]):
        raise ValueError("Incompatible V5 checkpoint or normalization")
    return model


def run_job(job):
    root, partition, name, seed, resume, smoke = job
    torch.set_num_threads(1)
    directory = root / ("smoke" if smoke else partition) / name / f"seed-{seed}"
    output = directory / "primary.json"
    if resume and output.exists():
        return json.loads(output.read_text())
    splits, _ = sources(root, partition)
    params = root / "inputs" / partition / "normalizer.json"
    schedule = json.loads((root / "feasibility.json").read_text())[partition]["schedule"]
    if smoke:
        env, processor, frame, _ = setup(root, partition, name)
        check_env(env, warn=True)
        stamp, direct = processor.latest(frame, as_of=env.evaluation_starts()[0])
        obs, info = env.reset(options={"start_time": stamp})
        if info["timestamp"] != stamp or not (obs[:-5] == direct).all():
            raise ValueError("Live and historical feature alignment differs")
    summary = train(config_for_v5(seed, smoke), directory, splits=splits, parameters=params, resume=resume,
                    feature_processor_factory=lambda path, mode, history: MultiTimeframe.load(
                        path, name, common=True, context=history if mode == "validation" else None),
                    evaluation_schedule=schedule)
    env, processor, _, _ = setup(root, partition, name, parameters=directory / "feature-normalization.json")
    result = {"configuration": name, "partition": partition, "seed": seed, "training": summary}
    for label in ("final", "best"):
        model = load_model(directory, label, env, processor)
        episodes = [metrics(*policy_episode(env, model, start)) for start in env.evaluation_starts()]
        result[label] = {"episodes": episodes, "score": sum(row["return"] for row in episodes) / len(episodes)}
    if not smoke and summary["simulated_market_hours"] != 101376:
        raise RuntimeError("Mismatched training exposure")
    _write_json(output, result)
    print(f"{partition} {name} {seed}: {result['final']['score']:+.2%}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    prepare(args.root)
    if args.prepare_only:
        return
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(run_job, [(args.root, "fold-1", name, 42, True, True) for name in CONFIGS]):
            if not row["training"]["reload_verified"]:
                raise RuntimeError("V5 smoke gate failed")
        if args.smoke_only:
            return
        def run(partitions):
            return list(pool.map(run_job, [(args.root, partition, name, seed, args.resume, False)
                                           for partition in partitions for name in CONFIGS for seed in SEEDS]))
        rows = run(FOLDS)
        scores = {name: sum(row["final"]["score"] for row in rows if row["configuration"] == name) / 9
                  for name in CONFIGS}
        winner = max(CONFIGS, key=scores.get)
        _write_json(args.root / "selection.json", {"scores": scores, "selected": winner})
        run(("original",))


if __name__ == "__main__":
    main()

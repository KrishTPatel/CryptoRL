"""Phase 10 architecture research with a locked chronological protocol."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import itertools
import json
from pathlib import Path

import pandas as pd
from stable_baselines3.common.env_checker import check_env
import torch

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_validation_partition
from old_versions.bitcoin.shared.feature_processor import DEFAULT_PARAMETERS, FeatureProcessor
from old_versions.bitcoin.shared.phase8_folds import FOLDS, prepare_folds
from old_versions.bitcoin.shared.phase8_metrics import metrics, policy_episode
from old_versions.bitcoin.shared.recurrent_inference import RecurrentInference
from old_versions.bitcoin.V1.run_ppo_experiments import SEEDS
from old_versions.bitcoin.V4.run_ppo_v4 import ROOT as V4_ROOT, Spec, config_for
from old_versions.bitcoin.V4.trading_env_v4 import CryptoTradingEnvV4
from old_versions.bitcoin.V1.train_ppo import _write_json, algorithm_class, train


ROOT = Path("models/ppo_v6/phase10")
ARCHITECTURES = {"Control": (64, None), "MLP-Large": (199, None), "R1": (64, 32), "R2": (64, 64)}
EXTRA = {"extra-2024": ("2024-11-01", "2025-01-24")}
PROTOCOL = {
    "architectures": ARCHITECTURES, "seeds": SEEDS, "primary_folds": FOLDS,
    "secondary": ["original", *EXTRA],
    "additional_fold": EXTRA,
    "hour_budget": 101376,
    "selection": "Highest mean final-checkpoint net return across the nine primary seed–fold cells; ties use listed architecture order.",
    "secondary_design": "Train every architecture and seed on original and extra developing histories. Neither enters selection.",
    "memory_reset_period_decisions": 6,
    "capacity_match": "Choose feedforward width minimizing absolute parameter-count difference to R2, before training.",
}


def configuration(name, seed, smoke=False):
    width, hidden = ARCHITECTURES[name]
    return replace(
        config_for(Spec(1., 12, .999, .01), seed, hours=2304 if smoke else 101376),
        environment_version="v6", actor_layers=[width, width], critic_layers=[width, width],
        recurrent_hidden=hidden, policy="MlpLstmPolicy" if hidden else "MlpPolicy",
    )


def references(root, partition):
    if partition == "original":
        return SPLIT_DIR, DEFAULT_PARAMETERS
    folder = root / "folds" / partition
    return folder, folder / "normalizer.json"


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    target = root / "protocol.json"
    expected = json.loads(json.dumps(PROTOCOL))
    if target.exists() and json.loads(target.read_text()) != expected:
        raise ValueError("Protocol differs from the saved experiment")
    _write_json(target, expected)
    coverage = prepare_folds(root / "folds", ranges={**FOLDS, **EXTRA})
    reference = json.loads((V4_ROOT / "analysis/experiment_summary.json").read_text())
    for name in FOLDS:
        if coverage[name]["evaluation_windows"] != reference["coverage"][name]["evaluation_windows"]:
            raise ValueError("Phase 8 development windows differ")
    sample = next(run for run in reference["runs"] if run["partition"] == "original")
    coverage["original"] = {"evaluation_windows":
        [{"start": row["start_utc"], "end": row["end_utc"]} for row in sample["final"]["episodes"]]}
    _write_json(root / "coverage.json", coverage)
    return coverage


def setup(root, partition, normalizer=None, *, cost=1):
    splits, params = references(root, partition)
    candles = load_validation_partition(splits)
    processor = FeatureProcessor.load(params if normalizer is None else normalizer)
    env = CryptoTradingEnvV4(candles, processor, mode="validation", episode_steps=720,
                            hourly_gamma=.999, decision_hours=12, fee=.001 * cost, slippage=.0005 * cost,
                            reward_config={"lambda_turnover": 1., "lambda_drawdown": 0.})
    expected = json.loads((root / "coverage.json").read_text())[partition]["evaluation_windows"]
    if [time.isoformat() for time in env.evaluation_starts()] != [row["start"] for row in expected]:
        raise ValueError("Evaluation schedule differs from the registered windows")
    return env, candles, processor


def load_model(directory, name, label="final", env=None):
    metadata = json.loads((directory / "metadata.json").read_text())
    config = configuration(name, metadata["configuration"]["seed"])
    actual = metadata.get("architecture", {})
    expected = {"policy": config.policy, "actor": config.actor_layers, "critic": config.critic_layers,
                "activation": config.activation, "lstm_hidden": config.recurrent_hidden,
                "lstm_layers": int(config.recurrent_hidden is not None),
                "separate_actor_critic_lstm": config.recurrent_hidden is not None,
                "parameters": metadata["parameter_count"]}
    if metadata["model_version"] != "ppo_v6" or actual != expected:
        raise ValueError("Incompatible V6 architecture")
    model = algorithm_class(config).load(directory / f"{label}.zip", env=env, device="cpu")
    keys = ("architecture", "environment", "environment_version", "reward_configuration",
            "normalization_sha256", "evaluation_schedule")
    normalizer = directory / "feature-normalization.json"
    if (getattr(model, "reward_experiment_signature", None) != {key: metadata[key] for key in keys}
            or sha256(normalizer.read_bytes()).hexdigest() != metadata["normalization_sha256"]
            or sum(parameter.numel() for parameter in model.policy.parameters()) != actual["parameters"]
            or (env is not None and [t.isoformat() for t in env.evaluation_starts()] != metadata["evaluation_schedule"])):
        raise ValueError("V6 checkpoint metadata, normalizer, or schedule differs")
    return model


def episode(env, model, start, *, reset_every=None):
    choose = RecurrentInference(model, reset_every=reset_every).choose if hasattr(model.policy, "lstm_actor") else None
    return policy_episode(env, model, start, choose=choose)


def run_job(job):
    root, partition, name, seed, resume, smoke = job
    torch.set_num_threads(1)
    directory = root / ("smoke" if smoke else partition) / name / f"seed-{seed}"
    output = directory / "primary.json"
    if resume and output.exists():
        return json.loads(output.read_text())
    splits, params = references(root, partition)
    env, _, _ = setup(root, partition)
    if smoke:
        check_env(env, warn=True)
    config = configuration(name, seed, smoke)
    summary = train(config, directory, splits=splits, parameters=params, resume=resume,
                    evaluation_schedule=env.evaluation_starts())
    run = {"architecture": name, "partition": partition, "seed": seed, "training": summary}
    for label in ("final", "best"):
        model = load_model(directory, name, label, env)
        rows = [metrics(*episode(env, model, start)) for start in env.evaluation_starts()]
        run[label] = {"episodes": rows, "score": sum(row["return"] for row in rows) / len(rows)}
    _write_json(output, run)
    print(f"{partition} {name} {seed}: {run['final']['score']:+.2%}", flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    prepare(args.root)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(run_job, [(args.root, "fold-1", name, 42, True, True) for name in ("R1", "R2")]):
            if not row["training"]["reload_verified"] or row["training"]["simulated_market_hours"] != 2304:
                raise ValueError("Recurrent smoke gate failed")
        if args.smoke_only:
            return
        def run(partitions):
            jobs = itertools.product(partitions, ARCHITECTURES, SEEDS)
            return list(pool.map(run_job, [(args.root, p, name, seed, args.resume, False) for p, name, seed in jobs]))
        primary = run(FOLDS)
        scores = {name: sum(row["final"]["score"] for row in primary if row["architecture"] == name) / 9
                  for name in ARCHITECTURES}
        _write_json(args.root / "selection.json", {"scores": scores, "selected": max(ARCHITECTURES, key=scores.get)})
        run(("original", *EXTRA))


if __name__ == "__main__":
    main()

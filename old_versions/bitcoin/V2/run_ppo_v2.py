"""Run the PPO V2 smoke gate and independent seed/threshold experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import subprocess
import sys

from stable_baselines3.common.env_checker import check_env

from old_versions.bitcoin.V1.run_ppo_experiments import SEEDS
from old_versions.bitcoin.V2.trading_env_v2 import CryptoTradingEnvV2
from old_versions.bitcoin.V1.train_ppo import PPOConfig


ROOT = Path("models/ppo_v2/phase6")
THRESHOLDS = (0, 5, 10)


def run_name(threshold, seed):
    return f"threshold-{threshold:02d}-seed-{seed}"


def configuration(seed, threshold, smoke=False):
    budget = 10_000 if smoke else 100_000
    return PPOConfig(seed=seed, total_timesteps=budget, milestones=[budget],
                     checkpoint_every=2048 if smoke else 20_480,
                     validation_every=2048 if smoke else 50_000, validation_episode_steps=720,
                     resumable=True, environment_version="v2", rebalance_threshold=threshold / 100)


def launch(root, name, config, resume):
    spec = root / f"{name}.json"
    contents = json.dumps(asdict(config), indent=2) + "\n"
    if spec.exists() and spec.read_text() != contents:
        raise ValueError(f"Configuration mismatch for {name}")
    if not spec.exists():
        spec.write_text(contents)
    command = [sys.executable, "-B", "-m", "old_versions.bitcoin.V1.train_ppo",
               "--run-dir", str(root / name), "--config", str(spec)]
    if resume:
        command.append("--resume")
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    smoke = "smoke-10000-seed42-threshold05"
    if not (args.root / smoke / "training_summary.json").exists():
        for mode in ("train", "validation"):
            check_env(CryptoTradingEnvV2.from_split(mode), warn=True)
        print("V2 check_env passed on training and validation", flush=True)
        launch(args.root, smoke, configuration(42, 5, smoke=True), args.resume)
    summary = json.loads((args.root / smoke / "training_summary.json").read_text())
    if not summary["reload_verified"] or not summary["changed_parameters"] or summary["actual_timesteps"] != 10240:
        raise RuntimeError("V2 smoke gate failed")
    if not args.smoke_only:
        def run(job):
            threshold, seed = job
            launch(args.root, run_name(threshold, seed), configuration(seed, threshold), args.resume)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run, itertools.product(THRESHOLDS, SEEDS)))


if __name__ == "__main__":
    main()

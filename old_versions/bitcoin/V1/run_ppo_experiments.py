"""Launch or resume the independent Phase 5 CPU PPO experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

from old_versions.bitcoin.V1.train_ppo import PPOConfig


SEEDS = (42, 123, 456)
BUDGETS = (100_000, 250_000, 500_000)
DEFAULT_ROOT = Path("models/ppo_v1/phase5")


def experiment_config(seed):
    return PPOConfig(seed=seed, total_timesteps=BUDGETS[-1], milestones=list(BUDGETS),
                     checkpoint_every=20_480, validation_every=50_000,
                     validation_episode_steps=720, resumable=True)


def run_seed(root, seed, resume):
    route = root / f"seed-{seed}"
    configuration = root / f"seed-{seed}.json"
    spec = json.dumps(asdict(experiment_config(seed)), indent=2) + "\n"
    if configuration.exists():
        if configuration.read_text() != spec:
            raise ValueError(f"Configuration differs for seed {seed}")
    else:
        configuration.write_text(spec)
    command = [sys.executable, "-B", "-m", "old_versions.bitcoin.V1.train_ppo",
               "--run-dir", str(route), "--config", str(configuration)]
    if resume:
        command.append("--resume")
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((args.root / f"seed-{seed}").exists() for seed in SEEDS):
        parser.error("Experiment exists; choose a new root or use --resume")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda seed: run_seed(args.root, seed, args.resume), SEEDS))


if __name__ == "__main__":
    main()

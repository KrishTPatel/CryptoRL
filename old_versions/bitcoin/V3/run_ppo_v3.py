"""Run the Phase 7 reward-shaping control and independent PPO experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path

from stable_baselines3.common.env_checker import check_env

from old_versions.bitcoin.V1.run_ppo_experiments import SEEDS
from old_versions.bitcoin.V2.run_ppo_v2 import configuration as v2_configuration, launch
from old_versions.bitcoin.V1.trading_env_v1 import CryptoTradingEnvV1
from old_versions.bitcoin.V2.trading_env_v2 import CryptoTradingEnvV2


ROOT = Path("models/ppo_v3/phase7")
CONFIGURATIONS = {
    "Control": ("v2", 0.0, 0.0), "T1": ("v2", 0.10, 0.0),
    "T2": ("v2", 0.50, 0.0), "T3": ("v2", 1.00, 0.0),
    "D1": ("v2", 0.0, 5.0), "TD1": ("v2", 0.50, 5.0),
    "V1-T2": ("v1", 0.50, 0.0),
}


def configuration(name, seed, *, smoke=False):
    version, turnover, drawdown = CONFIGURATIONS[name]
    config = v2_configuration(seed, 10, smoke=smoke)
    config.environment_version = version
    config.reward_config = {"lambda_turnover": turnover, "lambda_drawdown": drawdown}
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    smoke = "smoke-td1-seed-42"
    if not (args.root / smoke / "training_summary.json").exists():
        for name, (version, _, _) in CONFIGURATIONS.items():
            cls = CryptoTradingEnvV1 if version == "v1" else CryptoTradingEnvV2
            extras = {} if version == "v1" else {"rebalance_threshold": 0.1}
            for mode in ("train", "validation"):
                check_env(cls.from_split(mode, reward_config=configuration(name, 42).reward_config,
                                         **extras), warn=True)
        print("check_env passed on training and validation for all seven configurations", flush=True)
        launch(args.root, smoke, configuration("TD1", 42, smoke=True), args.resume)
    summary = json.loads((args.root / smoke / "training_summary.json").read_text())
    if not summary["reload_verified"] or not summary["changed_parameters"] or summary["actual_timesteps"] != 10240:
        raise RuntimeError("V3 smoke gate failed")
    if not args.smoke_only:
        def run(job):
            name, seed = job
            launch(args.root, f"{name}-seed-{seed}", configuration(name, seed), args.resume)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run, itertools.product(CONFIGURATIONS, SEEDS)))


if __name__ == "__main__":
    main()

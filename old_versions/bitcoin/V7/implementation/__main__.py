"""Fetch bounded candles or run the capped V7 smoke and calibration pilot."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from cryptorl.inference import frozen_models
from cryptorl.v7.data import BAR, DATA, coinbase, folds, kraken, load, publish
from cryptorl.v7.environment import GAE, GAMMA, Reward, TradingV7, fit
from cryptorl.v7.evaluate import benchmark, frozen_v4, hourly_windows, policy, quantiles, replay


def save(path, value):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    path.write_text(content)


def calibrate(frame, normalizer):
    env = TradingV7(frame, normalizer, steps=864)
    rng = np.random.default_rng(42)
    runs = [replay(env, benchmark("random5", 42 + i), int(index))
            for i, index in enumerate(rng.choice(env.starts, size=5, replace=False))]
    rows = [row for run in runs for row in run["steps"]]
    nonzero = [abs(row["reward_parts"]["base"]) for row in rows if row["reward_parts"]["base"]]
    typical = np.median(nonzero)
    turnover = np.median([row["turnover"] for row in rows if row["fill"]])
    drawdowns = np.diff([0, *(row["drawdown"] for row in rows)])
    drawdown = np.median(drawdowns[drawdowns > 0])
    values = {"turnover": float(.15*typical/turnover), "frequency": float(.15*typical),
              "drawdown": float(.15*typical/drawdown), "loss": .15}
    configurations = {"Control": (), "T": ("turnover",), "F": ("frequency",),
                      "TF": ("turnover", "frequency"), "TFD": ("turnover", "frequency", "drawdown"),
                      "TFL": ("turnover", "frequency", "loss"), "Full": tuple(values)}
    report = {"bars": len(rows), "fills": sum(row["fill"] is not None for row in rows),
              "base_abs_nonzero": quantiles(nonzero), "median_filled_turnover": float(turnover),
              "median_drawdown_increase": float(drawdown), "coefficients": values,
              "proposed_ranges": {name: [value/3, value*2] for name, value in values.items()}}
    return report, {name: Reward(**{key: values[key] for key in keys}) for name, keys in configurations.items()}


def pilot(directory, steps, episode_steps):
    if steps not in (256, 512, 1024, 2048) or episode_steps < 288:
        raise ValueError("Pilot budget is 256–2,048 steps per variant and at least one evaluation day")
    torch.set_num_threads(1)
    frame, summary = load(directory)
    partitions = list(folds(frame, summary["start"], summary["end_exclusive"]))
    train, validation, split = partitions[0]
    output = directory / "pilot"
    output.mkdir(exist_ok=False)
    normalizer = fit(train)
    prepared = []
    for fold_train, fold_val, boundary in partitions:
        parameters = fit(fold_train)
        TradingV7(fold_train, parameters, steps=episode_steps)
        TradingV7(fold_val, parameters, steps=episode_steps)
        prepared.append({**boundary, "train_rows": len(fold_train), "validation_rows": len(fold_val)})
    save(output / "folds.json", prepared)
    save(output / "normalizer.json", normalizer)
    reference, configurations = calibrate(train, normalizer)
    training = TradingV7(train, normalizer, steps=episode_steps, training=True)
    check_env(training, warn=True)
    _, models = frozen_models()
    _, v4, v4_normalizer = models["V4-42"]
    windows = hourly_windows(pd.concat([train, validation]), v4_normalizer)
    candidate = TradingV7(validation, normalizer, steps=episode_steps)
    chosen = next(int(index) for index in candidate.starts
                  if (candidate.times.iloc[index]+BAR).hour % 12 == 0
                  and (candidate.times.iloc[index]+BAR).minute == 0
                  and all(candidate.times.iloc[index]+BAR*(1+j) in windows for j in range(0, episode_steps, 144)))
    save(output / "design.json", {"dataset": summary, "fold": split, "gamma": GAMMA, "gae_lambda": GAE,
                                  "n_steps": 256, "batch_size": 64, "entropy": .01, "seed": 42,
                                  "budget_per_variant": steps, "episode_steps": episode_steps,
                                  "market_hours_per_variant": steps/12, "calibration": reference,
                                  "configurations": {key: asdict(value) for key, value in configurations.items()}})
    result = []
    for name, coefficients in configurations.items():
        env = TradingV7(train, normalizer, steps=episode_steps, training=True, reward=coefficients)
        model = PPO("MlpPolicy", env, seed=42, device="cpu", n_steps=256, batch_size=64, n_epochs=10,
                    ent_coef=.01, gamma=GAMMA, gae_lambda=GAE)
        start = perf_counter()
        model.learn(steps)
        elapsed = perf_counter()-start
        advantages = model.rollout_buffer.advantages.flatten()
        scores = model.logger.name_to_value
        model.save(output / f"{name}.zip")
        for cost in (0, 1, 2):
            evaluation = TradingV7(validation, normalizer, steps=episode_steps, costs=cost, reward=coefficients)
            actor = replay(evaluation, policy(model), chosen)
            paths = {"V7-" + name: actor}
            # One common benchmark set per cost; the two matched controls depend on the actor.
            peers = ("frequency_match", "exposure_match")
            if name == "Control":
                peers += ("cash", "buy_hold", "fixed25", "fixed50", "fixed75", "sma", "rsi", "random5")
                paths["frozen_v4_seed42"] = replay(evaluation, frozen_v4(v4, windows), chosen)
            paths.update({peer: replay(evaluation, benchmark(peer, 42, actor), chosen) for peer in peers})
            with gzip.open(output / f"{name}-cost{cost}.json.gz", "wt") as stream:
                json.dump(paths, stream, allow_nan=False, separators=(",", ":"))
            result.append({"variant": name, "cost": cost, "seconds": elapsed, "advantage": quantiles(advantages),
                           "value_loss": float(scores["train/value_loss"]), "ppo_entropy": float(-scores["train/entropy_loss"]),
                           "scores": {peer: spec["metrics"] for peer, spec in paths.items()}})
        print(name, f"{elapsed:.2f}s", result[-2]["scores"]["V7-" + name]["degeneracy"], flush=True)
    save(output / "results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DATA)
    commands = parser.add_subparsers(dest="command", required=True)
    acquire = commands.add_parser("fetch")
    acquire.add_argument("--start", required=True)
    acquire.add_argument("--end", required=True)
    acquire.add_argument("--kraken-csv", type=Path)
    acquire.add_argument("--reuse-coinbase", type=Path, default=DATA)
    screen = commands.add_parser("screen")
    screen.add_argument("--advance-to", type=int, choices=(25000, 100000, 300000, 1216512), default=25000)
    screen.add_argument("--seeds", type=int, nargs="+", default=[42])
    smoke = commands.add_parser("pilot")
    smoke.add_argument("--steps", type=int, default=1024)
    smoke.add_argument("--episode-steps", type=int, default=864)
    args = parser.parse_args()
    if args.command == "fetch":
        if (args.directory / "dataset.json").exists():
            parser.error("Use a new directory to preserve the existing dataset and experiment provenance")
        source = "Kraken spot XBT/USD OHLCVT" if args.kraken_csv else "Coinbase Exchange BTC-USD public candles"
        if args.kraken_csv:
            frame = kraken(args.kraken_csv, args.start, args.end)
        else:
            cached = None
            if (args.reuse_coinbase / "dataset.json").exists():
                candidate, metadata = load(args.reuse_coinbase)
                if metadata["source"] == source:
                    cached = candidate
            frame = coinbase(args.start, args.end, args.directory / "coinbase-pages", cached)
        print(json.dumps(publish(args.directory, frame, args.start, args.end, source), indent=2))
    elif args.command == "screen":
        from cryptorl.v7.screen import screen_phase
        screen_phase(args.directory, args.advance_to, args.seeds)
    else:
        pilot(args.directory, args.steps, args.episode_steps)


if __name__ == "__main__":
    main()

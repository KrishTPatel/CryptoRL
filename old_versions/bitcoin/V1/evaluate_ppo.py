"""Compare a saved PPO V1 policy with simulated BTC and cash benchmarks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_validation_partition
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.random_agent import run_random_episode
from old_versions.bitcoin.V1.trading_env_v1 import BUY, HOLD, SELL, CryptoTradingEnvV1


def run_episode(env, choose, start):
    observation, initial = env.reset(options={"start_time": start})
    steps = []
    done = False
    while not done:
        action = int(choose(observation, len(steps)))
        observation, reward, terminated, truncated, info = env.step(action)
        steps.append({**info, "action": info.get("action", action), "reward": reward})
        done = terminated or truncated
    return initial, steps


def episode_metrics(initial, steps):
    final = steps[-1]
    fills = [step["trade"] for step in steps if step.get("trade") is not None]
    metrics = {
        "start_utc": initial["timestamp"].isoformat(),
        "end_utc": final["timestamp"].isoformat(),
        "steps": len(steps),
        "starting_value": initial["portfolio_value"],
        "final_value": final["portfolio_value"],
        "return": final["portfolio_value"] / initial["portfolio_value"] - 1,
        "max_drawdown": final["max_drawdown"],
        "trades": len(fills),
        "fees": sum(fill["fee"] for fill in fills),
        "slippage": sum(fill["slippage_cost"] for fill in fills),
        "avg_btc_exposure": float(np.mean([
            row["btc"] * row["price"] / row["portfolio_value"] for row in steps
        ])),
        "actions": {label: sum(row["action"] == action for row in steps)
                    for label, action in (("hold", HOLD), ("buy", BUY), ("sell", SELL))},
    }
    if "target_action" in final:
        from old_versions.bitcoin.V2.trading_env_v2 import TARGETS

        metrics.update({
            "rebalances_requested": len(steps),
            "rebalances_executed": len(fills),
            "skipped_rebalances": sum(row["skipped_threshold"] for row in steps),
            "satisfied_requests": sum(row["target_already_satisfied"] for row in steps),
            "allocation_tracking_error": float(np.mean([row["allocation_tracking_error"] for row in steps])),
            "targets": {str(i): sum(row["target_action"] == i for row in steps) for i in range(len(TARGETS))},
        })
    return metrics


def aggregate(episodes):
    totals = {key: sum(row[key] for row in episodes)
              for key in ("steps", "starting_value", "final_value", "trades", "fees", "slippage")}
    return {
        **totals,
        "episodes": len(episodes),
        "mean_episode_return": float(np.mean([row["return"] for row in episodes])),
        "worst_episode_drawdown": max(row["max_drawdown"] for row in episodes),
        "avg_btc_exposure": sum(row["avg_btc_exposure"] * row["steps"] for row in episodes) / totals["steps"],
        "actions": {name: sum(row["actions"][name] for row in episodes)
                    for name in ("hold", "buy", "sell")},
    }


def evaluate(policy, env, buy_hold_env, seed):
    episodes, traces = [], []
    for index, start in enumerate(env.evaluation_starts()):
        options = {"start_time": start}
        runs = {
            "PPO": run_episode(env, lambda obs, _: policy.predict(obs, deterministic=True)[0], start),
            "Random": run_random_episode(env, seed=seed + index, options=options),
            "Buy and hold": run_episode(buy_hold_env, lambda _, step: BUY if step == 0 else HOLD, start),
            "Cash": run_episode(env, lambda *_: HOLD, start),
        }
        timestamps = [row["timestamp"] for row in runs["PPO"][1]]
        if any([row["timestamp"] for row in steps] != timestamps for _, steps in runs.values()):
            raise RuntimeError("Strategies did not use identical evaluation timestamps")
        episodes.append({name: episode_metrics(*run) for name, run in runs.items()})
        traces.append(runs)
    return {
        "label": "Historical simulation — validation only",
        "random_seed": seed,
        "episodes": episodes,
        "aggregate": {name: aggregate([episode[name] for episode in episodes]) for name in episodes[0]},
    }, traces


def make_charts(output, traces, run_directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(name, title, ylabel, draw):
        fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
        draw(ax)
        ax.set(title=f"Historical simulation | {title}", ylabel=ylabel)
        ax.grid(alpha=0.25)
        fig.savefig(output / f"{name}.png", dpi=140)
        plt.close(fig)

    colors = dict(zip(traces[0], ("C0", "C1", "C2", "C3")))

    def equity(ax):
        for i, episode in enumerate(traces):
            for name, (initial, rows) in episode.items():
                rows = [initial, *rows]
                ax.plot([row["timestamp"] for row in rows], [row["portfolio_value"] for row in rows],
                        color=colors[name], label=name if i == 0 else None)
        ax.legend()

    def price(ax):
        for i, episode in enumerate(traces):
            initial, rows = episode["PPO"]
            ax.plot([row["timestamp"] for row in [initial, *rows]],
                    [row["price"] for row in [initial, *rows]], color="0.45")
            for side, marker, color in (("buy", "^", "green"), ("sell", "v", "red")):
                fills = [row["trade"] for row in rows if row["trade"] and row["trade"]["side"] == side]
                ax.scatter([fill["timestamp"] for fill in fills],
                           [fill["execution_price"] for fill in fills], s=10, marker=marker,
                           color=color, label=side if i == 0 else None)
        ax.legend()

    def portfolio_trace(ax, fields):
        for i, episode in enumerate(traces):
            initial, rows = episode["PPO"]
            rows = [initial, *rows]
            for color, (label, metric) in enumerate(fields):
                ax.plot([row["timestamp"] for row in rows], [metric(row) for row in rows],
                        color=f"C{color}", label=label if i == 0 else None)
        if len(fields) > 1:
            ax.legend()

    save("portfolio_comparison", "Validation equity", "USD", equity)
    save("btc_price_and_fills", "BTC/USD and PPO executions", "USD per BTC", price)
    save("ppo_drawdown", "PPO drawdown", "%", lambda ax: portfolio_trace(
        ax, [("Drawdown", lambda row: 100 * row["drawdown"])]))
    save("ppo_allocation", "PPO allocation", "%", lambda ax: portfolio_trace(
        ax, [("Cash", lambda row: 100 * row["cash"] / row["portfolio_value"]),
             ("BTC", lambda row: 100 * row["btc"] * row["price"] / row["portfolio_value"])]))

    progress = pd.read_json(run_directory / "logs" / "progress.json", lines=True)
    validation = pd.read_json(run_directory / "validation.jsonl", lines=True)

    def progression(ax, frame, x, y, multiplier=1):
        selected = frame.dropna(subset=[y]) if y in frame else frame.iloc[:0]
        if len(selected):
            ax.plot(selected[x], selected[y] * multiplier, marker="o")
        else:
            ax.text(0.5, 0.5, "No completed training episodes", ha="center", transform=ax.transAxes)
        ax.set_xlabel("Training environment steps")

    save("training_reward", "Mean training episode reward", "Reward", lambda ax: progression(
        ax, progress, "time/total_timesteps", "rollout/ep_rew_mean"))
    save("validation_checkpoints", "Checkpoint validation return", "Mean net return (%)",
         lambda ax: progression(ax, validation, "timesteps", "mean_episode_return", 100))


def main():
    from stable_baselines3 import PPO
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best.zip")
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    args = parser.parse_args()
    torch.set_num_threads(1)
    metadata = json.loads((args.run_dir / "metadata.json").read_text())
    manifest = json.loads((args.splits / "manifest.json").read_text())
    if manifest["partitions"]["validation"] != metadata["dataset"]["validation"]:
        parser.error("Validation split does not match the saved run")
    params = args.run_dir / "feature-normalization.json"
    if sha256(params.read_bytes()).hexdigest() != metadata["normalization_sha256"]:
        parser.error("Saved normalizer does not match the saved run")
    processor = FeatureProcessor.load(params)
    candles = load_validation_partition(args.splits)
    settings = metadata["environment"]
    env = CryptoTradingEnvV1(candles, processor, mode="validation", **settings)
    buy_hold_settings = {**settings, "transaction_fraction": 1.0}
    buy_hold_env = CryptoTradingEnvV1(candles, processor, mode="validation", **buy_hold_settings)
    model = PPO.load(args.run_dir / args.checkpoint, device="cpu")
    if model.observation_space != env.observation_space or model.action_space != env.action_space:
        parser.error("Saved model spaces do not match the validation environment")
    report, traces = evaluate(model, env, buy_hold_env, metadata["configuration"]["seed"])
    report["checkpoint"] = args.checkpoint
    output = args.run_dir / "evaluation" / Path(args.checkpoint).stem
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    make_charts(output, traces, args.run_dir)
    print(json.dumps(report["aggregate"], indent=2))


if __name__ == "__main__":
    main()

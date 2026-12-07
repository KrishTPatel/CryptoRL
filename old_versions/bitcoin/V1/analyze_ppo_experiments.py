"""Evaluate Phase 5 checkpoints and generate historical-simulation reports."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import torch

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_validation_partition
from old_versions.bitcoin.V1.evaluate_ppo import run_episode
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.phase5_validation import (
    LENGTHS, PRIMARY, RANDOM_SEEDS, advanced_metrics, benchmark_signals, benchmarks,
    coverage, environments, mean_metrics, seed_statistics,
)
from old_versions.bitcoin.V1.run_ppo_experiments import BUDGETS, DEFAULT_ROOT, SEEDS


def read_json(path):
    return json.loads(path.read_text())


def ppo_episodes(model, env):
    if model.observation_space != env.observation_space or model.action_space != env.action_space:
        raise ValueError("Checkpoint spaces differ from the evaluation environment")
    traces = [run_episode(env, lambda obs, _: model.predict(obs, deterministic=True)[0], start)
              for start in env.evaluation_starts()]
    per_episode = [advanced_metrics(*trace) for trace in traces]
    return {"episodes": per_episode, "mean": mean_metrics(per_episode)}, traces


def best_saved_checkpoint(runs):
    """Describe the retrospective leaderboard without changing checkpoint selection."""
    return max(
        ({"seed": int(seed), "step": int(step), "return": row["lengths"][str(PRIMARY)]["mean"]["return"]}
         for seed, run in runs.items() for step, row in run["checkpoints"].items()),
        key=lambda item: (item["return"], -item["step"], -item["seed"]),
    )


def report_lines(result):
    coverage_data = result["coverage"]
    lines = [
        "# PPO V1 Phase 5 research report", "",
        "All results are historical simulations. The reserved test dataset was not opened.", "",
        "## Validation coverage", "",
        f"The validation split covers {coverage_data['start_utc']} through "
        f"{coverage_data['end_utc_exclusive']} (exclusive). It contains "
        f"{coverage_data['observed_candles']:,} observed candles and "
        f"{coverage_data['observation_windows']:,} usable observation windows.", "",
        "| Segment start (UTC) | End exclusive (UTC) | Hours | Indicator warm-up or invalid | Extra lookback loss | Usable windows |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in coverage_data["segments"]:
        lines.append(f"| {row['start_utc']} | {row['end_utc_exclusive']} | {row['hours']} | "
                     f"{row['indicator_warmup_or_invalid_rows']} | {row['additional_lookback_rows']} | "
                     f"{row['observation_windows']} |")
    lines += ["", "Missing candle opens (UTC)", ""]
    lines += [f"- {stamp}" for stamp in coverage_data["missing_candles_utc"]]
    lines += ["", "Each episode needs 197 initial contiguous candles and one new contiguous candle per step. "
              "Within a length, the greedy chronological schedule also keeps warm-up histories disjoint. "
              "Only one segment contains at least 1,441 usable observation windows, and that segment is too short "
              "for two complete 1,440-step episodes. The original 1,440-hour period is preserved.", "",
              "| Hours | Count | Observation start and final close (UTC) |", "|---:|---:|---|"]
    for length, windows in coverage_data["episodes"].items():
        for i, period in enumerate(windows):
            lines.append(f"| {length} | {i + 1}/{len(windows)} | {period['start']} → {period['end']} |")
    lines += ["", "Cross-length overlap in execution periods", "",
              "| Length A | Start A | Length B | Start B | Shared hours |", "|---:|---|---:|---|---:|"]
    for overlap in coverage_data["cross_length_overlaps"]:
        lines.append(f"| {overlap['length_a']} | {overlap['start_a']} | {overlap['length_b']} | "
                     f"{overlap['start_b']} | {overlap['hours']} |")
    lines += ["", "Different lengths reuse some market periods and are reported separately. The seed runs also "
              "reuse the same held-out validation periods. Seed dispersion describes algorithm variability.", "",
              "## Training and selection", "",
              "| Seed | Steps | Training seconds | Best validation step | Best mean 720h return |",
              "|---:|---:|---:|---:|---:|"]
    for seed, run in result["runs"].items():
        s = run["training"]
        lines.append(f"| {seed} | {s['actual_timesteps']:,} | {s['duration_seconds']:.2f} | "
                     f"{s['best_step']:,} | {s['best_mean_validation_return']:+.2%} |")
    winner = result["best"]
    lines += ["", f"The predefined score was mean net return across the 720-hour validation episodes. "
              f"Seed {winner['seed']} at {winner['step']:,} steps had the highest scheduled validation score "
              f"({winner['return']:+.2%}). Within a seed, ties keep the earliest checkpoint."]
    retrospective = result["best_saved"]
    lines += ["", f"Retrospective scoring of the recovery checkpoints found a highest saved score of "
              f"{retrospective['return']:+.2%} for seed {retrospective['seed']} at "
              f"{retrospective['step']:,} steps. The scheduled selection and best model files remain the "
              "predefined experiment outcome.", "",
              "### Primary checkpoint comparison", "",
              "| Seed | Requested steps | Actual steps | Mean return | Mean max drawdown | Mean fills/day | Mean costs | Hold | Mean turnover | Mean BTC exposure |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for seed, run in result["runs"].items():
        for budget, step in run["milestones"].items():
            m = run["checkpoints"][str(step)]["lengths"][str(PRIMARY)]["mean"]
            lines.append(f"| {seed} | {int(budget):,} | {step:,} | {m['return']:+.2%} | {m['max_drawdown']:.2%} | "
                         f"{m['trades_per_day']:.2f} | ${m['total_cost']:.2f} | {m['hold_share']:.1%} | "
                         f"{m['turnover']:.2f}× | {m['avg_btc_exposure']:.1%} |")
    lines += ["", "| Requested steps | Seed mean | Median | Sample SD | Range |",
              "|---:|---:|---:|---:|---:|"]
    for budget, lengths in result["seed_statistics"].items():
        m = lengths[str(PRIMARY)]["return"]
        lines.append(f"| {int(budget):,} | {m['mean']:+.2%} | {m['median']:+.2%} | {m['std']:.2%} | "
                     f"{m['min']:+.2%} to {m['max']:+.2%} |")
    lines += ["", "| Requested steps | Mean Sharpe | Mean Sortino | Mean annualized volatility |",
              "|---:|---:|---:|---:|"]
    for budget, lengths in result["seed_statistics"].items():
        m = lengths[str(PRIMARY)]
        def metric(name, fmt):
            value = m[name]["mean"]
            return "undefined" if value is None else format(value, fmt)
        lines.append(f"| {int(budget):,} | {metric('sharpe', '.2f')} | "
                     f"{metric('sortino', '.2f')} | {metric('annualized_volatility', '.2%')} |")
    early = result["seed_statistics"][str(BUDGETS[0])][str(PRIMARY)]
    late = result["seed_statistics"][str(BUDGETS[-1])][str(PRIMARY)]
    lines += ["", f"From the first to the final milestone, the seed mean return moved from "
              f"{early['return']['mean']:+.2%} to {late['return']['mean']:+.2%}. Mean fills per day moved "
              f"from {early['trades_per_day']['mean']:.2f} to {late['trades_per_day']['mean']:.2f} and "
              f"mean costs moved from ${early['total_cost']['mean']:.2f} to ${late['total_cost']['mean']:.2f}."]
    lines += ["", "### Benchmarks and episode-length comparison", "",
              "The table compares the selected PPO checkpoint and benchmark means at each length.", "",
              "| Hours | Strategy | Mean net return | Mean max drawdown | Mean fills | Mean costs | Mean BTC exposure |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    champion = result["runs"][str(winner["seed"])]["checkpoints"][str(winner["step"])]
    for length, strategies in result["benchmarks"].items():
        rows = {**strategies, "Selected PPO": champion["lengths"][length]}
        for name, data in rows.items():
            m = data["mean"]
            lines.append(f"| {length} | {name} | {m['return']:+.2%} | {m['max_drawdown']:.2%} | "
                         f"{m['trades']:.1f} | ${m['total_cost']:.2f} | {m['avg_btc_exposure']:.1%} |")
    lines += ["", "### Transaction cost sensitivity and turnover", "",
              "Frozen policies use the same 720-hour periods with zero, standard, and double fee and slippage rates. "
              "Changed simulated balances can affect subsequent policy actions.", "",
              "| Requested steps | Zero cost return | Standard return | Double cost return |",
              "|---:|---:|---:|---:|"]
    for budget, stats in result["sensitivity_seed_statistics"].items():
        lines.append(f"| {int(budget):,} | {stats['0']['return']['mean']:+.2%} | "
                     f"{stats['1']['return']['mean']:+.2%} | {stats['2']['return']['mean']:+.2%} |")
    lines.extend(["", "The table below compares turnover on the original 1,440-hour period.", "",
                  "| Seed | Requested steps | Fills | Costs | Hold | Turnover | Avg BTC position | Return |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"])
    if result["smoke_reference"]:
        m = result["smoke_reference"]["mean"]
        lines.append(f"| 42 (smoke) | 10,000 | {m['trades']:.0f} | ${m['total_cost']:.2f} | "
                     f"{m['hold_share']:.1%} | {m['turnover']:.2f}× | "
                     f"${m['average_btc_position_usd']:.2f} | {m['return']:+.2%} |")
    for seed, run in result["runs"].items():
        for budget, step in run["milestones"].items():
            m = run["checkpoints"][str(step)]["lengths"]["1440"]["mean"]
            lines.append(f"| {seed} | {int(budget):,} | {m['trades']:.0f} | ${m['total_cost']:.2f} | "
                         f"{m['hold_share']:.1%} | {m['turnover']:.2f}× | ${m['average_btc_position_usd']:.2f} | "
                         f"{m['return']:+.2%} |")
    lines += ["", "## Methods and limitations", "",
              "- Fixed allocations begin at target and check at 24-hour intervals thereafter. They rebalance "
              "when close-marked exposure differs by at least five percentage points. SMA holds BTC when "
              "the completed 20-hour SMA exceeds the 50-hour SMA. RSI uses simple rolling 14-hour gains and "
              "losses, buys below 30, sells above 70, and holds otherwise.",
              "- Benchmark target orders are determined at the decision close, then sized by the simulator at "
              "the execution open to hit the target after costs. All strategies share the PPO execution ledger.",
              "- Hourly arithmetic returns are adjacent close-marked equity changes. Volatility uses population "
              "standard deviation × √8,760 (365 × 24). Sharpe uses hourly mean divided by population standard "
              "deviation × √8,760, with zero risk-free rate. Sortino is hourly mean divided by RMS of negative "
              "hourly returns × √8,760, including zero contributions for nonnegative hours. Undefined ratios are null.",
              "- Turnover is gross executed notional divided by mean pre-step equity. Exposure is mean "
              "close-marked BTC value divided by equity. Trades per day are fills divided by steps/24. "
              "Drawdown is peak-to-trough on close marks. Final positions are marked without liquidation.",
              "- Episode metrics are averaged within seed first. Across seeds, the JSON reports mean, median, "
              "sample SD, minimum and maximum; undefined values are omitted with a defined sample count.",
              "- Checkpoint selection reuses validation outcomes. Three seeds and overlapping market periods "
              "provide descriptive comparisons. The experiment establishes neither profitability nor live readiness.",
              "", "Detailed data and all checkpoint metrics are in [experiment_summary.json](experiment_summary.json).", ""]
    return "\n".join(lines)


def charts(output, result, comparison_traces, root):
    def save(name, title, ylabel, draw, xlabel="Training environment steps"):
        fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
        draw(ax)
        ax.set(title=f"Historical simulation | {title}", ylabel=ylabel, xlabel=xlabel)
        ax.grid(alpha=0.25)
        fig.savefig(output / f"{name}.png", dpi=140)
        plt.close(fig)

    def trend(ax, key, scale=1):
        for seed, run in result["runs"].items():
            items = run["checkpoints"].items()
            ax.plot([int(step) for step, _ in items],
                    [row["lengths"][str(PRIMARY)]["mean"][key] * scale for _, row in items],
                    label=f"Seed {seed}")
        ax.legend()

    for name, title, unit, key, scale in (
        ("validation_returns", "720-hour validation return by seed", "Net return (%)", "return", 100),
        ("max_drawdown", "720-hour validation drawdown", "Mean maximum drawdown (%)", "max_drawdown", 100),
        ("transaction_costs", "720-hour mean transaction costs", "Fees plus slippage (USD)", "total_cost", 1),
        ("trade_frequency", "720-hour fill frequency", "Fills per day", "trades_per_day", 1),
    ):
        save(name, title, unit, lambda ax, k=key, s=scale: trend(ax, k, s))

    def variability(ax):
        rows = result["seed_statistics"]
        x = [int(budget) for budget in rows]
        y = [row[str(PRIMARY)]["return"]["mean"] * 100 for row in rows.values()]
        spread = [row[str(PRIMARY)]["return"]["std"] * 100 for row in rows.values()]
        ax.errorbar(x, y, yerr=spread, marker="o", capsize=5)

    save("mean_seed_variability", "720-hour return mean and sample SD", "Net return (%)", variability)

    def actions(ax):
        bottom = np.zeros(len(BUDGETS))
        for action in ("buy", "sell", "hold"):
            values = [row[str(PRIMARY)]["actions"][action]["mean"] / PRIMARY * 100
                      for row in result["seed_statistics"].values()]
            ax.bar([f"{budget:,}" for budget in BUDGETS], values, bottom=bottom, label=action.title())
            bottom += values
        ax.legend()

    save("action_distributions", "Mean PPO actions across seeds", "Share (%)", actions,
         xlabel="Requested training steps")

    def comparison(ax, allocation=False):
        names = list(comparison_traces[0])
        for index, episode in enumerate(comparison_traces):
            for j, name in enumerate(names):
                if allocation and name != "Selected PPO":
                    continue
                initial, steps = episode[name]
                rows = [initial, *steps]
                t = [row["timestamp"] for row in rows]
                values = [row["portfolio_value"] for row in rows]
                if allocation:
                    for k, key in enumerate(("cash", "btc")):
                        y = [100 * row[key] * (row["price"] if key == "btc" else 1) / v
                             for row, v in zip(rows, values)]
                        ax.plot(t, y, color=f"C{k}", label=key.upper() if not index else None)
                else:
                    ax.plot(t, values, color=f"C{j % 10}", linestyle="--" if j >= 10 else "-",
                            label=name if not index else None)
        ax.legend(ncol=3, fontsize=8)

    save("benchmark_equity", "Selected PPO and benchmarks on primary episodes", "USD",
         comparison, xlabel="UTC")
    save("portfolio_allocation", "Selected PPO allocation", "Allocation (%)",
         lambda ax: comparison(ax, allocation=True), xlabel="UTC")

    def rewards(ax):
        for seed in SEEDS:
            frames = [pd.read_json(path, lines=True) for path in
                      sorted((root / f"seed-{seed}").glob("logs*/progress.json")) if path.stat().st_size]
            data = pd.concat(frames).drop_duplicates("time/total_timesteps", keep="last")
            data = data.sort_values("time/total_timesteps")
            ax.plot(data["time/total_timesteps"], data["rollout/ep_rew_mean"], label=f"Seed {seed}")
        ax.legend()

    save("training_reward", "Mean training episode reward", "Reward", rewards)


def analyze(root, splits, output):
    torch.set_num_threads(1)
    root, output = Path(root), Path(output)
    meta = read_json(root / f"seed-{SEEDS[0]}" / "metadata.json")
    manifest = read_json(Path(splits) / "manifest.json")
    if meta["dataset"]["validation"] != manifest["partitions"]["validation"]:
        raise ValueError("Validation dataset differs from the saved run")
    candles = load_validation_partition(splits)
    parameter_path = root / f"seed-{SEEDS[0]}" / "feature-normalization.json"
    processor = FeatureProcessor.load(parameter_path)
    envs = environments(candles, processor, meta["environment"])
    cost_envs = {multiple: environments(candles, processor, meta["environment"],
                                        lengths=(PRIMARY,), cost_multiple=multiple)[PRIMARY]
                 for multiple in (0, 2)}
    signals = benchmark_signals(candles)
    result = {"label": "Historical simulations — validation only",
              "coverage": coverage(candles, processor, envs), "benchmarks": {}, "runs": {}}
    smoke = root.parent / "smoke-10000-seed42"
    result["smoke_reference"] = None
    if (smoke / "best.zip").exists():
        smoke_meta = read_json(smoke / "metadata.json")
        if (smoke_meta["dataset"]["validation"], smoke_meta["normalization_sha256"],
                smoke_meta["environment"]) != (meta["dataset"]["validation"],
                                                meta["normalization_sha256"], meta["environment"]):
            raise ValueError("Smoke run uses different validation or execution inputs")
        result["smoke_reference"], _ = ppo_episodes(PPO.load(smoke / "best.zip", device="cpu"), envs[1440])
    comparison_traces = []
    for length, env in envs.items():
        runs = [benchmarks(env, start, signals) for start in env.evaluation_starts()]
        metrics = {name: [advanced_metrics(*run[name]) for run in runs] for name in runs[0]}
        result["benchmarks"][str(length)] = {
            name: {"episodes": rows, "mean": mean_metrics(rows)} for name, rows in metrics.items()
        }
        if length == PRIMARY:
            comparison_traces = runs
    winner = max(
        ({"seed": seed, "step": summary["best_step"], "return": summary["best_mean_validation_return"]}
         for seed in SEEDS
         for summary in [read_json(root / f"seed-{seed}" / "training_summary.json")]),
        key=lambda item: (item["return"], -item["step"], -item["seed"]),
    )
    result["best"] = winner
    for seed in SEEDS:
        directory = root / f"seed-{seed}"
        metadata = read_json(directory / "metadata.json")
        if (metadata["environment"], metadata["dataset"], metadata["normalization_sha256"]) != (
            meta["environment"], meta["dataset"], meta["normalization_sha256"]
        ) or sha256((directory / "feature-normalization.json").read_bytes()).hexdigest() != meta["normalization_sha256"]:
            raise ValueError(f"Seed {seed} does not match the experiment data or environment")
        summary = read_json(directory / "training_summary.json")
        rollout = metadata["configuration"]["n_steps"]
        milestones = {str(budget): ((budget + rollout - 1) // rollout) * rollout for budget in BUDGETS}
        detailed = {*milestones.values(), summary["best_step"]}
        run = {"training": summary, "milestones": milestones, "checkpoints": {}}
        checkpoints = {int(path.stem.split("_")[1]): path
                       for path in (directory / "checkpoints").glob("step_????????.zip")}
        checkpoints.setdefault(summary["best_step"], directory / "best.zip")
        for step, path in sorted(checkpoints.items()):
            model = PPO.load(path, device="cpu")
            lengths, sensitivity = {}, {}
            for length in LENGTHS if step in detailed else (PRIMARY,):
                eval_result, traces = ppo_episodes(model, envs[length])
                lengths[str(length)] = eval_result
                if length == PRIMARY and (seed, step) == (winner["seed"], winner["step"]):
                    for episode, trace in zip(comparison_traces, traces):
                        episode["Selected PPO"] = trace
            if step in detailed:
                sensitivity["1"] = lengths[str(PRIMARY)]
                for multiple, env in cost_envs.items():
                    sensitivity[str(multiple)], _ = ppo_episodes(model, env)
            run["checkpoints"][str(step)] = {"lengths": lengths, "cost_sensitivity": sensitivity}
        result["runs"][str(seed)] = run
        (directory / "evaluation.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
        print(f"Evaluated seed {seed}: {len(run['checkpoints'])} checkpoints", flush=True)
    result["seed_statistics"], result["sensitivity_seed_statistics"] = {}, {}
    for budget in map(str, BUDGETS):
        rows = [run["checkpoints"][str(run["milestones"][budget])] for run in result["runs"].values()]
        result["seed_statistics"][budget] = {
            str(length): seed_statistics([row["lengths"][str(length)]["mean"] for row in rows])
            for length in LENGTHS
        }
        result["sensitivity_seed_statistics"][budget] = {
            multiple: seed_statistics([row["cost_sensitivity"][multiple]["mean"] for row in rows])
            for multiple in ("0", "1", "2")
        }
    result["random_seed_statistics"] = {
        length: seed_statistics([metrics[f"Random {seed}"]["mean"] for seed in RANDOM_SEEDS])
        for length, metrics in result["benchmarks"].items()
    }
    result["best_saved"] = best_saved_checkpoint(result["runs"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "experiment_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "research_report.md").write_text(report_lines(result))
    charts(output, result, comparison_traces, root)
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    winner = analyze(args.root, args.splits, args.output or args.root / "analysis")
    print(json.dumps(winner, indent=2))


if __name__ == "__main__":
    main()

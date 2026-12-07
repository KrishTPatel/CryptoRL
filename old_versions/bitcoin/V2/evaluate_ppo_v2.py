"""Validation-only comparisons and charts for the PPO V2 experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
import torch

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_validation_partition
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.phase5_validation import (
    LENGTHS, PRIMARY, advanced_metrics, benchmark_signals, benchmarks, mean_metrics, seed_statistics,
)
from old_versions.bitcoin.V1.run_ppo_experiments import SEEDS
from old_versions.bitcoin.V2.run_ppo_v2 import ROOT, THRESHOLDS, run_name
from old_versions.bitcoin.V2.trading_env_v2 import TARGETS, CryptoTradingEnvV2


V1_ROOT = Path("models/ppo_v1/phase5")


def read(path):
    return json.loads(path.read_text())


def load_v2(path, env=None):
    model = PPO.load(path, env=env, device="cpu")
    if (model.action_space.n != len(TARGETS) or model.action_space.start != 0
            or model.observation_space.shape != (269,) or model.observation_space.high[-1] != 1):
        raise ValueError("Checkpoint does not use the PPO V2 observation and action schemas")
    return model


def target_rollout(env, start, choose):
    obs, initial = env.reset(options={"start_time": start})
    rows = []
    for _ in range(env.episode_steps):
        obs, reward, term, trunc, info = env.step(int(choose(obs)))
        rows.append({**info, "reward": reward})
        if term or trunc:
            break
    return advanced_metrics(initial, rows), (initial, rows)


def evaluate(env, choose_for_start):
    cases = [target_rollout(env, start, choose_for_start(index))
             for index, start in enumerate(env.evaluation_starts())]
    episodes, traces = zip(*cases)
    return {"episodes": list(episodes), "mean": mean_metrics(episodes)}, traces


def policy_runner(model):
    return lambda _: lambda obs: model.predict(obs, deterministic=True)[0]


def random_runner(seed):
    def for_start(index):
        rng = np.random.default_rng(seed + index)
        return lambda _: rng.integers(len(TARGETS))
    return for_start


def evaluate_suite(root, v1_root, splits):
    torch.set_num_threads(1)
    manifest = read(splits / "manifest.json")["partitions"]["validation"]
    reference = read(v1_root / "analysis/experiment_summary.json")
    reference_meta = read(v1_root / "seed-42/metadata.json")
    if reference_meta["dataset"]["validation"] != manifest:
        raise ValueError("Phase 5 validation data differs")
    candles = load_validation_partition(splits)
    groups, policy_traces = {}, {}
    for threshold in THRESHOLDS:
        runs = {}
        for seed in SEEDS:
            path = root / run_name(threshold, seed)
            metadata = read(path / "metadata.json")
            settings = metadata["environment"]
            params = path / "feature-normalization.json"
            if (metadata["model_version"] != "ppo_v2" or metadata["dataset"]["validation"] != manifest
                    or sha256(params.read_bytes()).hexdigest() != metadata["normalization_sha256"]
                    or metadata["normalization_sha256"] != reference_meta["normalization_sha256"]
                    or settings["rebalance_threshold"] != threshold / 100
                    or any(settings[key] != reference_meta["environment"][key]
                           for key in ("initial_cash", "episode_steps", "fee", "slippage"))):
                raise ValueError(f"Incompatible experiment metadata for {path}")
            if seed == SEEDS[0]:
                processor = FeatureProcessor.load(params)
                envs = {length: CryptoTradingEnvV2(candles, processor, mode="validation",
                                                  **{**settings, "episode_steps": length})
                        for length in LENGTHS}
                for length, env in envs.items():
                    expected = reference["coverage"]["episodes"][str(length)]
                    if [stamp.isoformat() for stamp in env.evaluation_starts()] != [row["start"] for row in expected]:
                        raise ValueError("V1 and V2 evaluation periods differ")
                cost_envs = {str(cost): CryptoTradingEnvV2(
                    candles, processor, mode="validation", **{
                        **settings, "episode_steps": PRIMARY,
                        "fee": cost * settings["fee"], "slippage": cost * settings["slippage"],
                    }) for cost in (0, 2)}
                gate_envs = {str(gate): CryptoTradingEnvV2(
                    candles, processor, mode="validation", **{
                        **settings, "episode_steps": PRIMARY, "rebalance_threshold": gate / 100,
                    }) for gate in THRESHOLDS if gate != threshold}
            training = read(path / "training_summary.json")
            models = {}
            for label in ("final", "best"):
                model = load_v2(path / f"{label}.zip", envs[PRIMARY])
                lengths, sensitivity = {}, {}
                for length, env in envs.items():
                    lengths[str(length)], traces = evaluate(env, policy_runner(model))
                    if length == PRIMARY:
                        policy_traces[threshold, seed, label] = traces
                sensitivity["1"] = lengths[str(PRIMARY)]
                for cost, env in cost_envs.items():
                    sensitivity[cost], _ = evaluate(env, policy_runner(model))
                models[label] = {"timesteps": model.num_timesteps, "lengths": lengths, "sensitivity": sensitivity}
                if label == "final":
                    models[label]["frozen_gate_sensitivity"] = {
                        str(threshold): lengths[str(PRIMARY)],
                        **{gate: evaluate(env, policy_runner(model))[0] for gate, env in gate_envs.items()},
                    }
            runs[str(seed)] = {"training": training, "models": models}
            (path / "evaluation.json").write_text(json.dumps(runs[str(seed)], indent=2, allow_nan=False) + "\n")
            print(f"Evaluated {path.name}", flush=True)
        random = {str(seed): {str(length): evaluate(env, random_runner(seed))[0]
                             for length, env in envs.items()} for seed in SEEDS}
        groups[str(threshold)] = {
            "runs": runs, "random_targets": random,
            "random_target_seed_stats": {
                str(length): seed_statistics([row[str(length)]["mean"] for row in random.values()])
                for length in LENGTHS
            },
            "seed_stats": {label: {str(length): seed_statistics([
                row["models"][label]["lengths"][str(length)]["mean"] for row in runs.values()
            ]) for length in LENGTHS} for label in ("final", "best")},
            "sensitivity_seed_stats": {label: {cost: seed_statistics([
                row["models"][label]["sensitivity"][cost]["mean"] for row in runs.values()
            ]) for cost in ("0", "1", "2")} for label in ("final", "best")},
            "frozen_gate_seed_stats": {str(gate): seed_statistics([
                row["models"]["final"]["frozen_gate_sensitivity"][str(gate)]["mean"] for row in runs.values()
            ]) for gate in THRESHOLDS},
        }
    winner = max(
        ((float(row["training"]["best_mean_validation_return"]), int(threshold), int(seed))
         for threshold, group in groups.items() for seed, row in group["runs"].items()),
        key=lambda item: (item[0], -item[1], -item[2]),
    )
    v1_matched = {seed: run["checkpoints"][str(run["milestones"]["100000"])]
                  for seed, run in reference["runs"].items()}
    result = {
        "label": "Historical simulations — validation only", "v2": groups,
        "winner": {"threshold_pct": winner[1], "seed": winner[2], "return": winner[0]},
        "periods": reference["coverage"]["episodes"], "overlaps": reference["coverage"]["cross_length_overlaps"],
        "traditional_benchmarks": reference["benchmarks"],
        "v1_100k_matched": v1_matched, "v1_100k_stats": reference["seed_statistics"]["100000"],
        "v1_100k_sensitivity": reference["sensitivity_seed_statistics"]["100000"],
        "v1_selected_summary": reference["best"],
        "v1_selected": reference["runs"][str(reference["best"]["seed"])]["checkpoints"][str(reference["best"]["step"])],
        "smoke": read(root / "smoke-10000-seed42-threshold05/training_summary.json"),
    }
    # Only traces required for the research figures need rebuilding after benchmark metrics are reused.
    from old_versions.bitcoin.V1.trading_env_v1 import CryptoTradingEnvV1
    benchmark_env = CryptoTradingEnvV1(candles, processor, mode="validation",
                                      **{**reference_meta["environment"], "episode_steps": PRIMARY})
    signals = benchmark_signals(candles)
    selected_traces = policy_traces[winner[1], winner[2], "best"]
    comparison = [benchmarks(benchmark_env, start, signals) for start in benchmark_env.evaluation_starts()]
    for episode, trace in zip(comparison, selected_traces):
        episode["Selected V2"] = trace
    return result, comparison


def research_report(data):
    winner = data["winner"]
    lines = [
        "# PPO V2 Phase 6 research report", "", "All results are historical simulations on validation data.", "",
        "## Protocol", "",
        "V2 requests 0–100% BTC in 10-point steps. Each request is decided at the candle close. "
        "The simulator measures exposure at the following open and sizes the signed order to achieve the target after "
        "fees and slippage at that reference price. Equity is marked at the following close. Allocations within 1e-12 "
        "of the target are treated as satisfied. Other deviations strictly below the threshold are skipped; "
        "values within 1e-12 of the threshold count as equality and can execute. This includes 0% and 100% targets.",
        "", "The four primary 720-hour windows match Phase 5. Seven 360-hour and one 1,440-hour results are "
        "reported separately in the JSON, including cross-length overlap. All policies use the same execution costs "
        "and initial capital. V1 results and traditional metrics are reused from the verified Phase 5 analysis.",
        "", "Let p be the reference open, E be opening equity, B be opening BTC value and t be the target. "
        "For a buy, the all-in cost per BTC is k and quantity is (tE − B) / (p + t(k − p)). "
        "For a sell, k is the net proceeds per BTC and quantity is (B − tE) / (p + t(k − p)). "
        "Orders are capped by available cash or BTC, and existing V1 fees and slippage enter k once.",
        "", "Best checkpoints use mean net return across the four primary episodes. The fixed-budget comparison "
        "uses the final checkpoint from each independent run. Comparisons across lengths, seeds and thresholds "
        "reuse market periods. They are descriptive.", "",
        "| Threshold | Seed | Steps | Duration s | Final return | Best step | Best return | Final fills/day | Final costs | Final turnover | Skips/episode |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for threshold, group in data["v2"].items():
        for seed, row in group["runs"].items():
            train = row["training"]
            final = row["models"]["final"]["lengths"]["720"]["mean"]
            best = row["models"]["best"]["lengths"]["720"]["mean"]
            lines.append(f"| {threshold} pp | {seed} | {train['actual_timesteps']:,} | {train['duration_seconds']:.2f} | "
                         f"{final['return']:+.2%} | {train['best_step']:,} | {best['return']:+.2%} | "
                         f"{final['trades_per_day']:.2f} | ${final['total_cost']:.2f} | "
                         f"{final['turnover']:.2f}× | {final['skipped_rebalances']:.1f} |")
    lines += ["", f"The best scheduled V2 configuration was {winner['threshold_pct']} pp, seed {winner['seed']}, "
              f"with {winner['return']:+.2%} mean net return.", "",
              "## Matched-budget comparison", "",
              "V2 at 0 pp versus V1 estimates the effect of changing the action space without a no-trade band. "
              "Comparing V2 thresholds measures the combined effect of the gate and policies adapting to it during "
              "training. Cost sensitivity below holds the selected weights fixed.", "",
              "| Version | Mean final return | Seed SD | Mean max drawdown | Sharpe | Costs | Fills/day | Turnover |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    rows = {"V1": data["v1_100k_stats"]["720"], **{
        f"V2 {threshold} pp": group["seed_stats"]["final"]["720"] for threshold, group in data["v2"].items()
    }}
    for name, metrics in rows.items():
        def m(key):
            return metrics[key]["mean"]
        sharpe = m("sharpe")
        sharpe_label = f"{sharpe:.2f}" if sharpe is not None else "undefined"
        lines.append(f"| {name} | {m('return'):+.2%} | {metrics['return']['std']:.2%} | "
                     f"{m('max_drawdown'):.2%} | {sharpe_label} | ${m('total_cost'):.2f} | "
                     f"{m('trades_per_day'):.2f} | {m('turnover'):.2f}× |")
    lines += ["", "## Transaction cost sensitivity", "",
              "| Version | Zero | Standard | Double |", "|---|---:|---:|---:|"]
    sensitivity = {"V1": data["v1_100k_sensitivity"], **{
        f"V2 {threshold} pp": group["sensitivity_seed_stats"]["final"] for threshold, group in data["v2"].items()
    }}
    for name, values in sensitivity.items():
        lines.append("| " + name + " | " + " | ".join(
            f"{values[cost]['return']['mean']:+.2%}" for cost in ("0", "1", "2")) + " |")
    lines += ["", "## Frozen-policy threshold sensitivity", "",
              "The rows hold final weights fixed and change the execution gate across the same four windows. "
              "Cells show net return and fills per day, averaged across seeds. Changed executed allocations can "
              "affect later requests through the portfolio observation.", "",
              "| Trained gate | Execute at 0 pp | Execute at 5 pp | Execute at 10 pp |",
              "|---|---:|---:|---:|"]
    for threshold, group in data["v2"].items():
        entries = [f"{row['return']['mean']:+.2%} / {row['trades_per_day']['mean']:.2f}"
                   for row in group["frozen_gate_seed_stats"].values()]
        lines.append(f"| {threshold} pp | " + " | ".join(entries) + " |")
    lines += ["", "## Primary benchmarks", "",
              "| Strategy | Mean 720h return | Mean fills/day | Mean costs |",
              "|---|---:|---:|---:|"]
    benchmarks = {name: row["mean"] for name, row in data["traditional_benchmarks"]["720"].items()}
    benchmarks["Previously selected V1"] = data["v1_selected"]["lengths"]["720"]["mean"]
    benchmarks["Selected V2"] = data["v2"][str(winner["threshold_pct"])]["runs"][str(winner["seed"])]["models"]["best"]["lengths"]["720"]["mean"]
    for threshold, group in data["v2"].items():
        benchmarks[f"Random target {threshold} pp, seed mean"] = {
            name: group["random_target_seed_stats"]["720"][name]["mean"]
            for name in ("return", "trades_per_day", "total_cost")
        }
    for name, row in benchmarks.items():
        lines.append(f"| {name} | {row['return']:+.2%} | {row['trades_per_day']:.2f} | ${row['total_cost']:.2f} |")
    lines += ["", "Returns, turnover, annualization, drawdown, Sharpe and Sortino use the Phase 5 formulas "
              "(8,760 hourly periods per year, zero risk-free and downside target). Tracking error is the "
              "mean absolute requested-versus-post-execution difference at the opening reference price, including skips. "
              "The allocation chart shows close-marked exposure, which can drift after an execution. "
              "Undefined risk ratios are recorded as null.", "",
              "See [experiment_summary.json](experiment_summary.json) for per-episode values, cross-length overlap, "
              "random target benchmarks, and seed means, medians, sample deviations, ranges and counts. "
              "Checkpoint selection on the same validation data and shared market periods limit inference. "
              "These results do not establish profitability or readiness for real trading.", ""]
    return "\n".join(lines)


def make_charts(output, result, comparison):
    def save(filename, title, ylabel, draw, xlabel=""):
        fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
        draw(ax)
        ax.set(title=f"Historical simulation | {title}", ylabel=ylabel, xlabel=xlabel)
        ax.grid(alpha=0.22)
        fig.savefig(output / f"{filename}.png", dpi=140)
        plt.close(fig)

    groups = {"V1": result["v1_100k_stats"]["720"], **{
        f"V2 {key} pp": group["seed_stats"]["final"]["720"] for key, group in result["v2"].items()
    }}
    labels = list(groups)

    def bars(ax, key, scale=1, deviation=False):
        mean = [group[key]["mean"] * scale for group in groups.values()]
        errors = [group[key]["std"] * scale for group in groups.values()] if deviation else None
        ax.bar(labels, mean, yerr=errors, capsize=5, color=["0.4", "C0", "C1", "C2"])

    save("v1_vs_v2_returns", "Matched-budget validation returns", "Net return (%)",
         lambda ax: bars(ax, "return", 100))
    save("seed_variability", "Mean validation return and sample seed SD", "Net return (%)",
         lambda ax: bars(ax, "return", 100, True))
    save("transaction_costs", "Mean modeled fees and slippage", "USD per episode",
         lambda ax: bars(ax, "total_cost"))

    def threshold_performance(ax):
        for seed in SEEDS:
            for label, style in (("final", "-"), ("best", "--")):
                means = [group["runs"][str(seed)]["models"][label]["lengths"]["720"]["mean"]["return"] * 100
                         for group in result["v2"].values()]
                ax.plot(THRESHOLDS, means, marker="o", linestyle=style, label=f"{seed} {label}")
        ax.legend(ncol=3)
        ax.set_xticks(THRESHOLDS)

    save("threshold_performance", "Net returns by threshold and seed", "Net return (%)",
         threshold_performance, "Threshold (percentage points)")

    def trading(ax):
        twin = ax.twinx()
        x = np.arange(len(labels))
        ax.bar(x - 0.18, [group["trades_per_day"]["mean"] for group in groups.values()],
               width=0.36, label="Fills/day")
        twin.bar(x + 0.18, [group["turnover"]["mean"] for group in groups.values()],
                 color="C1", width=0.36, label="Turnover")
        ax.set_xticks(x, labels)
        twin.set_ylabel("Turnover (× equity)")
        ax.legend(loc="upper left")
        twin.legend(loc="upper right")

    save("trade_frequency_and_turnover", "Rebalancing activity", "Fills per day", trading)

    def distribution(ax):
        x = np.arange(len(TARGETS))
        for i, (threshold, group) in enumerate(result["v2"].items()):
            counts = group["seed_stats"]["final"]["720"]["targets"]
            ax.bar(x + (i - 1) * 0.26, [100 * counts[str(j)]["mean"] / PRIMARY for j in x],
                   width=0.26, label=f"{threshold} pp")
        ax.set_xticks(x, [f"{target:.0%}" for target in TARGETS])
        ax.legend()

    save("target_distribution", "Requested BTC targets across seeds", "Requests (%)", distribution, "BTC target")

    def traces(ax, kind):
        for i, episode in enumerate(comparison):
            initial, rows = episode["Selected V2"]
            midpoint = [row["timestamp"] for row in rows]
            if kind == "equity":
                for j, (label, (start, path)) in enumerate(episode.items()):
                    seq = [start, *path]
                    ax.plot([r["timestamp"] for r in seq], [r["portfolio_value"] for r in seq],
                            color=f"C{j % 10}", linestyle="--" if j >= 10 else "-",
                            linewidth=2 if label == "Selected V2" else 1, label=label if i == 0 else None)
            elif kind == "allocation":
                ax.plot(midpoint, [100 * row["target_allocation"] for row in rows], color="C1",
                        alpha=0.6, label="Requested" if i == 0 else None)
                ax.plot(midpoint, [100 * row["btc"] * row["price"] / row["portfolio_value"] for row in rows],
                        color="C0", label="Actual at close" if i == 0 else None)
            elif kind == "btc":
                ax.plot(midpoint, [row["price"] for row in rows], color="0.45")
                for side, marker, color in (("buy", "^", "green"), ("sell", "v", "red")):
                    fills = [row["trade"] for row in rows if row["trade"] and row["trade"]["side"] == side]
                    ax.scatter([fill["timestamp"] for fill in fills], [fill["execution_price"] for fill in fills],
                               s=8, marker=marker, color=color, label=side if i == 0 else None)
            elif kind == "drawdown":
                ax.plot(midpoint, [100 * row["drawdown"] for row in rows], color="C0")
        if kind != "drawdown":
            ax.legend(fontsize=8, ncol=3)

    for filename, title, unit, kind in (
        ("benchmark_equity", "Selected V2 versus traditional benchmarks", "Equity (USD)", "equity"),
        ("requested_vs_actual_allocation", "Requested and close-marked BTC exposure", "%", "allocation"),
        ("btc_price_and_rebalances", "BTC/USD and selected V2 fills", "USD per BTC", "btc"),
        ("portfolio_drawdown", "Selected V2 close-marked drawdown", "%", "drawdown"),
    ):
        save(filename, title, unit, lambda ax, k=kind: traces(ax, k), "UTC")

    def cost_sensitivity(ax):
        strategies = {"V1": result["v1_100k_sensitivity"], **{
            f"V2 {key} pp": group["sensitivity_seed_stats"]["final"] for key, group in result["v2"].items()
        }}
        for label, values in strategies.items():
            ax.plot(("Zero", "Standard", "Double"),
                    [100 * values[str(cost)]["return"]["mean"] for cost in (0, 1, 2)],
                    marker="o", label=label)
        ax.legend()

    save("transaction_cost_sensitivity", "Frozen policies under alternative costs", "Mean net return (%)",
         cost_sensitivity, "Fee and slippage scenario")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--v1-root", type=Path, default=V1_ROOT)
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    args = parser.parse_args()
    report, comparison = evaluate_suite(args.root, args.v1_root, args.splits)
    path = args.root / "analysis"
    path.mkdir(parents=True, exist_ok=True)
    (path / "experiment_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (path / "research_report.md").write_text(research_report(report))
    make_charts(path, report, comparison)
    print(json.dumps(report["winner"], indent=2))


if __name__ == "__main__":
    main()

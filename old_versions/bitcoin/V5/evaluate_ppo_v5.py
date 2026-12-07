"""Validation-only financial and market-timing analysis for Phase 9."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.multitimeframe import CONFIGS
from old_versions.bitcoin.shared.phase5_validation import advanced_metrics, benchmark_signals, benchmarks, describe, mean_metrics, seed_statistics, target_episode
from old_versions.bitcoin.shared.phase8_folds import FOLDS
from old_versions.bitcoin.shared.phase8_metrics import allocation_benchmark, metrics, policy_episode, regime_tags
from old_versions.bitcoin.V5.run_ppo_v5 import ROOT, V4_ROOT, load_model, setup, sources
from old_versions.bitcoin.V1.trading_env_v1 import CryptoTradingEnvV1
from old_versions.bitcoin.V4.trading_env_v4 import CryptoTradingEnvV4
from old_versions.bitcoin.V1.train_ppo import _write_json


def read(path):
    return json.loads(path.read_text())


class MeanReplacement:
    """Replace one normalized block with its fitted training mean during inference."""
    def __init__(self, policy, indexes):
        self.policy, self.indexes = policy, indexes

    def predict(self, obs, deterministic=True):
        values = obs.copy()
        values[self.indexes] = 0.
        return self.policy.predict(values, deterministic=deterministic)


def timing(initial, rows, interval=12):
    observations = [initial, *rows]
    result = {str(hours): {"exposure": [], "change": [], "forward_btc_return": []}
              for hours in (12, 24, 72)}
    equity_exposure = [row["btc"] * row["price"] / row["portfolio_value"] for row in observations]
    for i in range(interval, len(rows), interval):
        for hours, bucket in result.items():
            target = i + int(hours)
            if target >= len(observations):
                continue
            bucket["exposure"].append(equity_exposure[i])
            bucket["change"].append(equity_exposure[i] - equity_exposure[i - interval])
            bucket["forward_btc_return"].append(observations[target]["price"] / observations[i]["price"] - 1)
    return result


def correlation(x, y):
    if len(x) < 2 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def volatility(initial, rows):
    prices = pd.Series([initial["price"], *[row["price"] for row in rows]])
    annual = prices.pct_change().rolling(24).std(ddof=0) * np.sqrt(8760)
    buckets = {"high": [], "low": []}
    for i, row in enumerate(rows, 1):
        if np.isfinite(annual.iloc[i]):
            buckets["high" if annual.iloc[i] >= .55 else "low"].append(
                row["btc"] * row["price"] / row["portfolio_value"]
            )
    return {key: {"hours": len(value), "mean_exposure": float(np.mean(value)) if value else None}
            for key, value in buckets.items()}


def evaluate_job(job):
    root, directory = job
    torch.set_num_threads(1)
    run = read(directory / "primary.json")
    name, partition = run["configuration"], run["partition"]
    env, processor, frame, settings = setup(root, partition, name, parameters=directory / "feature-normalization.json")
    model = load_model(directory, "final", env, processor)
    _, frozen_hourly = sources(root, partition)
    hourly = CryptoTradingEnvV1(frame, FeatureProcessor.load(frozen_hourly), mode="validation", episode_steps=720)
    trend = frame.set_index("timestamp")["close"].pct_change(24)
    trend.index += pd.Timedelta(hours=1)
    run["cost_sensitivity"] = {str(cost): [] for cost in (0, 1, 2)}
    run["timing"], run["volatility"], run["comparators"] = [], [], []
    run["perturbations"] = {"4": []} if 4 in CONFIGS[name] else {}
    if 24 in CONFIGS[name]:
        run["perturbations"]["24"] = []
    cost_envs = {cost: CryptoTradingEnvV4(frame, processor, mode="validation",
                                        **{**settings, "fee": .001 * cost, "slippage": .0005 * cost})
                 for cost in (0, 2)}
    for i, start in enumerate(env.evaluation_starts()):
        initial, rows, actions = policy_episode(env, model, start)
        actual = metrics(initial, rows, actions)
        if not np.isclose(actual["return"], run["final"]["episodes"][i]["return"], atol=1e-12, rtol=0):
            raise ValueError("Saved V5 financial result differs from replay")
        run["cost_sensitivity"]["1"].append(actual)
        for cost, simulator in cost_envs.items():
            run["cost_sensitivity"][str(cost)].append(metrics(*policy_episode(simulator, model, start)))
        run["timing"].append(timing(initial, rows))
        run["volatility"].append(volatility(initial, rows))
        allocation = actual["avg_btc_exposure"]
        rng = np.random.default_rng(run["seed"] + i)
        run["comparators"].append({
            "exposure_matched": advanced_metrics(*allocation_benchmark(hourly, start, 12, allocation)),
            "same_clock_random": metrics(*policy_episode(env, None, start, choose=lambda *_: rng.integers(3))),
            "same_clock_trend": advanced_metrics(*target_episode(
                hourly, start, lambda row, hour: float(trend.loc[row["timestamp"]] > 0) if hour % 12 == 0 else None)),
        })
        offset = 0
        for block in processor.schema:
            end = offset + block["lookback"] * len(block["features"])
            h = str(block["hours"])
            if h in run["perturbations"]:
                altered = MeanReplacement(model, slice(offset, end))
                run["perturbations"][h].append(metrics(*policy_episode(env, altered, start)))
            offset = end
    _write_json(directory / "extended_evaluation.json", run)
    return run


def traditional(root, config, partition):
    env, processor, frame, _ = setup(root, partition, config)
    _, path = sources(root, partition)
    hourly = CryptoTradingEnvV1(frame, FeatureProcessor.load(path), mode="validation", episode_steps=720)
    signals = benchmark_signals(frame)
    traces = [benchmarks(hourly, start, signals) for start in env.evaluation_starts()]
    return {key: [advanced_metrics(*row[key]) for row in traces] for key in traces[0]}, traces


def stats(runs):
    by_period = {}
    for run in runs:
        for episode, comparator in zip(run["final"]["episodes"], run["comparators"]):
            for tag in regime_tags(episode):
                by_period.setdefault(tag, []).append({
                    "start": episode["start_utc"], "return": episode["return"],
                    "exposure": episode["avg_btc_exposure"], "trades_per_day": episode["trades_per_day"],
                    "matched_return": comparator["exposure_matched"]["return"],
                })
    pooled = {h: {field: [] for field in ("exposure", "change", "forward_btc_return")}
              for h in ("12", "24", "72")}
    correlations = {h: {"exposure": [], "change": []} for h in pooled}
    for run in runs:
        for horizon, destination in pooled.items():
            values = {key: [value for block in run["timing"] for value in block[horizon][key]]
                      for key in destination}
            for key, series in values.items():
                destination[key].extend(series)
            for key in ("exposure", "change"):
                correlations[horizon][key].append(correlation(values[key], values["forward_btc_return"]))
    return {
        "final": seed_statistics([mean_metrics(run["final"]["episodes"]) for run in runs]),
        "best": seed_statistics([mean_metrics(run["best"]["episodes"]) for run in runs]),
        "sensitivity": {str(cost): describe([float(np.mean([e["return"] for e in run["cost_sensitivity"][str(cost)]]))
                                             for run in runs]) for cost in (0, 1, 2)},
        "comparators": {key: describe([float(np.mean([row[key]["return"] for row in run["comparators"]]))
                                      for run in runs]) for key in runs[0]["comparators"][0]},
        "regimes": {key: {"periods": len({row["start"] for row in rows}),
                          **{field: float(np.mean([row[field] for row in rows]))
                             for field in ("return", "exposure", "trades_per_day", "matched_return")}}
                    for key, rows in by_period.items()},
        "volatility": {tag: {
            "seed_hours": sum(row[tag]["hours"] for run in runs for row in run["volatility"]),
            "exposure": float(np.average(
                [row[tag]["mean_exposure"] for run in runs for row in run["volatility"] if row[tag]["hours"]],
                weights=[row[tag]["hours"] for run in runs for row in run["volatility"] if row[tag]["hours"]],
            )) if any(row[tag]["hours"] for run in runs for row in run["volatility"]) else None,
        } for tag in ("high", "low")},
        "timing": {h: {"samples": len(rows["exposure"]),
                       **{key: {"pooled": correlation(rows[key], rows["forward_btc_return"]),
                                "seed_fold_stats": describe(correlations[h][key])} for key in ("exposure", "change")}}
                   for h, rows in pooled.items()},
        "perturbations": {h: describe([float(np.mean([e["return"] for e in run["perturbations"][h]])) for run in runs])
                          for h in runs[0]["perturbations"]},
    }


def analyze(root, jobs):
    chosen = read(root / "selection.json")
    paths = [root / partition / config / f"seed-{seed}"
             for partition in (*FOLDS, "original") for config in CONFIGS for seed in (42, 123, 456)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        runs = list(pool.map(evaluate_job, [(root, directory) for directory in paths]))
    result = {"protocol": read(root / "protocol.json"), "feasibility": read(root / "feasibility.json"),
              "selection": chosen, "runs": runs, "aggregate": {}, "traditional": {}}
    for scope, cohort in (("development", [row for row in runs if row["partition"] != "original"]),
                          ("original", [row for row in runs if row["partition"] == "original"])):
        result["aggregate"][scope] = {config: stats([run for run in cohort if run["configuration"] == config])
                                      for config in CONFIGS}
    selected = chosen["selected"]
    for partition in (*FOLDS, "original"):
        result["traditional"][partition], traces = traditional(root, selected, partition)
    directory = root / "original" / selected / "seed-42"
    env, processor, _, _ = setup(root, "original", selected, parameters=directory / "feature-normalization.json")
    model = load_model(directory, "final", env, processor)
    for start, row in zip(env.evaluation_starts(), traces):
        initial, hourly, _ = policy_episode(env, model, start)
        row["Selected V5 (seed 42)"] = initial, hourly
    v4 = read(V4_ROOT / "analysis/experiment_summary.json")
    result["reference_v4"] = {
        "development": v4["aggregate"]["development"][v4["selected"]]["return"]["mean"],
        "original": v4["historical_progression_original"]["V4 selected"],
        "historical_progression": v4["historical_progression_original"],
    }
    return result, traces


def report(data):
    selected = data["selection"]["selected"]
    lines = [
        "# PPO V5 Phase 9 feature ablation", "", "Historical simulations. Development selection used final checkpoints.", "",
        "## Feasibility and feature schema", "",
        "UTC buckets use the first open, highest high, lowest low, last close, and summed volume. A bucket is "
        "discarded if any constituent hour is missing or invalid. Completed higher-timeframe windows join "
        "backward by availability at close. A window expires after one timeframe, and indicators restart across gaps.",
        "", "The original 11-feature, 24-row higher-timeframe proposal needs 197 consecutive bars "
        "(788 hours for 4h and 197 days for daily). The first attempted revision kept full 4h features "
        "and shortened the daily indicators, but could not retain fold 2's Phase 8 schedule. No models used "
        "that attempt. Before training, the 4h schema was compacted to five seven-bar indicators and the daily "
        "schema to five three-bar indicators. All ten Phase 8 evaluation periods were retained.", "",
        "| Configuration | 1h block | 4h block | Daily block | Portfolio | Dimension |",
        "|---|---|---|---|---:|---:|",
        "| Control | 24 × 11 | — | — | 5 | 269 |",
        "| MT1 | 24 × 11 | 24 × 5 | — | 5 | 389 |",
        "| MT2 | 24 × 11 | — | 5 × 5 | 5 | 294 |",
        "| MT3 | 24 × 11 | 24 × 5 | 5 × 5 | 5 | 414 |",
        "", "The compact features are prior-close return, SMA divided by close minus one, simple-gain/loss "
        "RSI, population SD of simple returns, and volume divided by mean volume over the preceding bars. "
        "The 4h block needs 31 consecutive 4h bars; the daily block needs eight consecutive days. "
        "The unchanged hourly feature names, periods, and normalization are recorded in each checkpoint. "
        "Flattening uses timeframe order 1h/4h/24h, oldest-to-newest within each block, then the five V4 portfolio fields.",
        "", "| Partition | Train common observations | Train common starts | Validation common observations | Evaluation episodes | Full daily evaluation windows |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for partition, item in data["feasibility"].items():
        lines.append(f"| {partition} | {item['train_common_observations']:,} | {item['train_common_starts']:,} | "
                     f"{item['validation_common_observations']:,} | {len(item['schedule'])} | "
                     f"{item['coverage']['validation']['24']['full_11_feature_windows_in_partition']} |")
    lines += ["", "The common coverage is the intersection required by MT3. Validation can use preceding "
              "training observations to warm indicators but cannot use them for a validation trade or fit. "
              "All configurations share the same eligible training starts and exact evaluation windows. "
              "Normalization is frozen separately for each timeframe and fold. The full-coverage hourly results "
              "come from the selected Phase 8 configuration and are reported separately.", "",
              "## Development selection and original comparison", "",
              "| Cohort | Configuration | Final mean | Seed–fold SD | Best-checkpoint mean | Zero cost | Double cost | Turnover | Cost | Exposure-matched |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cohort, group in data["aggregate"].items():
        for name, stats in group.items():
            fields = stats["final"]
            lines.append(f"| {cohort} | {name} | {fields['return']['mean']:+.2%} | {fields['return']['std']:.2%} | "
                         f"{stats['best']['return']['mean']:+.2%} | {stats['sensitivity']['0']['mean']:+.2%} | "
                         f"{stats['sensitivity']['2']['mean']:+.2%} | {fields['turnover']['mean']:.2f}× | "
                         f"${fields['total_cost']['mean']:.2f} | {stats['comparators']['exposure_matched']['mean']:+.2%} |")
    lines += ["", f"Development selected **{selected}**. Full-coverage V4 returned "
              f"{data['reference_v4']['development']:+.2%} in development and "
              f"{data['reference_v4']['original']:+.2%} on original validation. "
              "Fixed-budget final scores determine feature selection; scheduled best scores reuse their own "
              "evaluation data and should be interpreted accordingly.", "",
              "| Partition | Configuration | Seed | Decisions | Market hours | Seconds | Final return | Best return |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in data["runs"]:
        train = row["training"]
        lines.append(f"| {row['partition']} | {row['configuration']} | {row['seed']} | {train['actual_timesteps']:,} | "
                     f"{train['simulated_market_hours']:,} | {train['duration_seconds']:.2f} | "
                     f"{row['final']['score']:+.2%} | {row['best']['score']:+.2%} |")
    lines += ["", "## Market timing and feature perturbations", "",
              "Exposure is marked BTC value divided by equity at decision time, before the next execution. "
              "Exposure change includes both allocation decisions and mark-to-market drift over the prior 12h. "
              "Pearson correlations use future BTC returns within the same episode and are retrospective. "
              "Horizons overlap and seeds reuse market histories.", "",
              "| Cohort | Configuration | Rising exposure | Falling exposure | Sideways exposure | High/low volatility exposure | Change vs next 12h / 24h / 72h BTC return |",
              "|---|---|---:|---:|---:|---|---|"]
    show = lambda value: "—" if value is None else f"{value:.1%}"
    for cohort, group in data["aggregate"].items():
        for name, stats in group.items():
            regimes = [show(stats["regimes"].get(key, {}).get("exposure")) for key in ("rising", "falling", "sideways")]
            vol = " / ".join(show(stats["volatility"][key]["exposure"]) for key in ("high", "low"))
            corr = [stats["timing"][key]["change"]["pooled"] for key in ("12", "24", "72")]
            lines.append(f"| {cohort} | {name} | " + " | ".join(regimes) + f" | {vol} | "
                         + " / ".join("—" if value is None else f"{value:+.3f}" for value in corr) + " |")
    lines += ["", "Rising/falling uses realized BTC episode returns of at least +5% or at most −5%; other "
              "episodes are sideways. High volatility refers to trailing 24-hour annualized BTC volatility ≥55%. "
              "A near-cash episode has mean exposure ≤1%; near-constant means hourly exposure SD ≤2 points.", "",
              "| Cohort | Configuration | Near-cash episodes | Near-constant episodes | Mean return when 4h block is replaced | Mean return when daily block is replaced |",
              "|---|---|---:|---:|---:|---:|"]
    for cohort, configurations in data["aggregate"].items():
        for name, stats in configurations.items():
            subset = [episode for row in data["runs"]
                      if row["configuration"] == name and (row["partition"] == "original") == (cohort == "original")
                      for episode in row["final"]["episodes"]]
            effects = [stats["perturbations"].get(h, {}).get("mean") for h in ("4", "24")]
            lines.append(f"| {cohort} | {name} | {sum(int(e['near_cash']) for e in subset)}/{len(subset)} | "
                         f"{sum(int(e['near_constant_exposure']) for e in subset)}/{len(subset)} | "
                         + " | ".join("—" if effect is None else f"{effect:+.2%}" for effect in effects) + " |")
    lines += ["", "Perturbations use the fitted training mean in one block with the model frozen. "
              "Joint inputs can still differ from the training distribution. These are sensitivity checks, "
              "while the primary ablation involves fresh training.", "", "## Traditional benchmarks", "",
              "| Benchmark | Mean development | Original validation |", "|---|---:|---:|"]
    original = data["traditional"]["original"]
    for name, episodes in original.items():
        dev = [[row["return"] for row in data["traditional"][partition][name]] for partition in FOLDS]
        lines.append(f"| {name} | {np.mean(dev):+.2%} | {np.mean([row['return'] for row in episodes]):+.2%} |")
    lines += ["", "Same-clock random and trend, retrospective exposure-matched returns, risk metrics, "
              "dispersion, raw timing values and cost scenarios are in [experiment_summary.json](experiment_summary.json). "
              "Cost scenarios replay frozen policies and can alter later actions via marked portfolio state. "
              "Two periods per development fold and shared market paths across seeds limit inference. "
              "Original validation is reused secondary evidence. The reserved test partition stayed sealed.", ""]
    return "\n".join(lines)


def charts(output, result, traces):
    development, original = (result["aggregate"][scope] for scope in ("development", "original"))
    names = list(CONFIGS)

    def save(name, y, draw, x=""):
        fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
        draw(ax)
        ax.set(title="Historical simulation | " + name.replace("_", " ").title(), ylabel=y, xlabel=x)
        ax.grid(alpha=.2)
        fig.savefig(output / f"{name}.png", dpi=140)
        plt.close(fig)

    def bars(ax, groups, key, scale=1., error=False):
        records = [groups[name]["final"][key] for name in names]
        ax.bar(names, [r["mean"] * scale for r in records],
               yerr=[r["std"] * scale for r in records] if error else None, capsize=4)

    save("development_returns", "Net return (%)", lambda ax: bars(ax, development, "return", 100))
    save("original_validation_returns", "Net return (%)", lambda ax: bars(ax, original, "return", 100))
    save("seed_variability", "Development net return (%)", lambda ax: bars(ax, development, "return", 100, True))

    def folds(ax):
        for name in names:
            ax.plot(list(FOLDS), [100 * np.mean([r["final"]["score"] for r in result["runs"]
                                                 if r["partition"] == p and r["configuration"] == name])
                                 for p in FOLDS], marker="o", label=name)
        ax.legend()

    save("fold_performance", "Net return (%)", folds)

    def costs(ax):
        for name in names:
            ax.plot(("Zero", "Standard", "Double"),
                    [100 * development[name]["sensitivity"][str(cost)]["mean"] for cost in (0, 1, 2)],
                    marker="o", label=name)
        ax.legend()

    save("zero_vs_standard_cost", "Development return (%)", costs)

    def regimes(ax):
        for i, tag in enumerate(("rising", "falling", "sideways")):
            ax.bar(np.arange(len(names)) + (i - 1) * .25,
                   [100 * development[name]["regimes"][tag]["exposure"] for name in names], width=.25, label=tag)
        ax.set_xticks(range(len(names)), names)
        ax.legend()

    save("regime_exposure", "Average BTC exposure (%)", regimes)

    def forwards(ax):
        for name in names:
            ax.plot((12, 24, 72), [development[name]["timing"][str(h)]["exposure"]["pooled"]
                                  for h in (12, 24, 72)], marker="o", label=name)
        ax.axhline(0, color="0.4", linewidth=.8)
        ax.legend()

    save("exposure_forward_returns", "Exposure vs forward return correlation", forwards, "Horizon (hours)")

    def equity(ax):
        for i, item in enumerate(traces):
            for j, (name, (initial, rows)) in enumerate(item.items()):
                values = [initial, *rows]
                ax.plot([r["timestamp"] for r in values], [r["portfolio_value"] for r in values],
                        color=f"C{j % 10}", linestyle="--" if j >= 10 else "-", label=name if not i else None)
        ax.legend(ncol=3, fontsize=8)

    save("benchmark_equity", "Equity (USD)", equity, "UTC")

    def turnover(ax):
        x = np.arange(len(names))
        ax.bar(x - .18, [development[name]["final"]["turnover"]["mean"] for name in names], .36, label="Turnover")
        ax.set_xticks(x, names)
        twin = ax.twinx()
        twin.bar(x + .18, [development[name]["final"]["total_cost"]["mean"] for name in names],
                 .36, color="C1", label="Costs")
        twin.set_ylabel("Fees plus slippage (USD)")
        ax.legend(loc="upper left")
        twin.legend(loc="upper right")

    save("turnover_and_costs", "Turnover (× equity)", turnover)

    def coverage(ax):
        for hours in ("1", "4", "24"):
            ax.plot(list(result["feasibility"]), [row["coverage"]["validation"][hours]["valid_candles"]
                                                  for row in result["feasibility"].values()],
                    marker="o", label=f"{hours}h")
        ax.set_yscale("log")
        ax.legend()

    save("candle_coverage", "Complete validation candles (log)", coverage)

    def warmup(ax):
        x = np.arange(len(result["feasibility"]))
        for i, hours in enumerate(("4", "24")):
            for j, field in enumerate(("fully_warmed_windows_in_partition", "full_11_feature_windows_in_partition")):
                ax.bar(x + (2 * i + j - 1.5) * .19, [
                    row["coverage"]["validation"][hours][field] for row in result["feasibility"].values()
                ], .19, label=f"{hours}h {'compact' if j == 0 else 'full'}")
        ax.set_xticks(x, list(result["feasibility"]))
        ax.legend(ncol=2)

    save("warmup_availability", "Available higher-timeframe windows", warmup)
    evolution = {**result["reference_v4"]["historical_progression"],
                 "V5 selected": original[result["selection"]["selected"]]["final"]["return"]["mean"]}
    save("historical_progression", "Original validation net return (%)",
         lambda ax: ax.bar(list(evolution), [100 * x for x in evolution.values()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result, traces = analyze(args.root, args.jobs)
    output = args.root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "experiment_summary.json", result)
    (output / "research_report.md").write_text(report(result))
    charts(output, result, traces)
    print(result["selection"])


if __name__ == "__main__":
    main()

"""Analyze completed Phase 8 runs and export historical simulation artifacts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, sleep

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_validation_partition
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.phase5_validation import advanced_metrics, benchmark_signals, benchmarks, describe, mean_metrics, target_episode
from old_versions.bitcoin.shared.phase8_metrics import allocation_benchmark, metrics, policy_episode, regime_tags
from old_versions.bitcoin.V4.run_ppo_v4 import ROOT, Spec, load_model
from old_versions.bitcoin.V1.trading_env_v1 import CryptoTradingEnvV1
from old_versions.bitcoin.V4.trading_env_v4 import CryptoTradingEnvV4
from old_versions.bitcoin.V1.train_ppo import _write_json


def read(path):
    return json.loads(path.read_text())


def load_environment(root, directory, partition):
    splits = SPLIT_DIR if partition == "original" else root / "folds" / partition
    frame = load_validation_partition(splits)
    meta = read(directory / "metadata.json")
    if meta["dataset"]["validation"] != read(splits / "manifest.json")["partitions"]["validation"]:
        raise ValueError("Validation snapshot differs from checkpoint")
    params = directory / "feature-normalization.json"
    if sha256(params.read_bytes()).hexdigest() != meta["normalization_sha256"]:
        raise ValueError("Normalizer differs from checkpoint")
    return frame, meta, FeatureProcessor.load(params)


def payoff(job):
    root, directory = job
    torch.set_num_threads(1)
    primary = directory / "primary.json"
    fingerprint = sha256(primary.read_bytes()).hexdigest()
    extended = directory / "extended_evaluation.json"
    if extended.exists():
        cached = read(extended)
        if cached.get("primary_sha256") == fingerprint:
            return cached
    run = read(primary)
    partition = run["partition"]
    frame, metadata, processor = load_environment(root, directory, partition)
    settings = {**metadata["environment"], "episode_steps": 720}
    standard = CryptoTradingEnvV4(frame, processor, mode="validation", **settings)
    hourly = CryptoTradingEnvV1(frame, processor, mode="validation",
                                **{key: value for key, value in settings.items()
                                   if key not in ("decision_hours", "hourly_gamma")})
    frozen = load_model(directory / "final.zip", metadata, standard)
    starts = standard.evaluation_starts()
    trend = frame.set_index("timestamp")["close"].pct_change(24)
    trend.index = trend.index + pd.Timedelta(hours=1)
    interval = standard.decision_hours
    systematic = []
    for i, start in enumerate(starts):
        standard_metrics = run["final"]["episodes"][i]
        allocation = standard_metrics["avg_btc_exposure"]
        matched = advanced_metrics(*allocation_benchmark(hourly, start, interval, allocation))
        rng = np.random.default_rng(run["seed"] + i)
        random = metrics(*policy_episode(standard, None, start, choose=lambda *_: rng.integers(3)))
        rule = advanced_metrics(*target_episode(
            hourly, start, lambda row, hour: float(trend.loc[row["timestamp"]] > 0)
            if hour % interval == 0 else None,
        ))
        fixed = advanced_metrics(*allocation_benchmark(hourly, start, interval, .5))
        systematic.append({"exposure_matched_retrospective": matched, "random_same_clock": random,
                           "trailing_24h_trend_same_clock": rule, "fixed_50_rebalanced": fixed})
    scenarios = {"1": run["final"]["episodes"]}
    for cost in (0, 2):
        scenario = CryptoTradingEnvV4(
            frame, processor, mode="validation", **{
                **settings, "fee": settings["fee"] * cost, "slippage": settings["slippage"] * cost,
            },
        )
        scenarios[str(cost)] = [metrics(*policy_episode(scenario, frozen, start)) for start in starts]
    run.update(cost_sensitivity=scenarios, diagnostic_benchmarks=systematic, primary_sha256=fingerprint)
    _write_json(extended, run)
    return run


def normalize_decision_metrics(run):
    # Reward/risk histories are hourly. Action shares describe the policy clock.
    groups = [run[label]["episodes"] for label in ("final", "best")]
    groups.extend(run["cost_sensitivity"].values())
    for episodes in groups:
        for episode in episodes:
            episode["hold_share"] = episode["actions"]["hold"] / episode["decisions"]
    return run


def summarize_runs(runs):
    fields = ("return", "final_value", "max_drawdown", "annualized_volatility", "sharpe", "sortino",
              "trades", "trades_per_day", "average_trade_notional", "turnover", "fees", "slippage",
              "total_cost", "avg_btc_exposure", "average_holding_hours", "sum_base_return_reward",
              "sum_turnover_penalty", "sum_shaped_reward", "decisions", "market_hours",
              "near_cash", "near_constant_exposure")
    rows = [mean_metrics(run["final"]["episodes"]) for run in runs]
    return {**{key: describe([row[key] for row in rows]) for key in fields},
            "actions": {action: describe([row["actions"][action] for row in rows])
                        for action in ("hold", "buy", "sell")}}


def chosen_regimes(runs):
    records = {}
    for run in runs:
        for row, benchmark in zip(run["final"]["episodes"], run.get("diagnostic_benchmarks", [])):
            for tag in regime_tags(row):
                records.setdefault(tag, []).append({
                    "return": row["return"], "btc_return": row["btc_return"],
                    "exposure": row["avg_btc_exposure"], "turnover": row["turnover"],
                    "trades_day": row["trades_per_day"],
                    "matched_return": benchmark["exposure_matched_retrospective"]["return"],
                    "period": row["start_utc"], "seed": run["seed"], "partition": run["partition"],
                })
    return {tag: {"period_count": len({row["period"] for row in rows}), "observations": rows,
                  "means": {key: float(np.mean([row[key] for row in rows]))
                            for key in ("return", "btc_return", "exposure", "turnover", "trades_day", "matched_return")}}
            for tag, rows in records.items()}


def intraperiod_volatility(root, selected, runs):
    """Describe high-volatility hours when the whole-episode cutoff is sparse."""
    groups = {"development": {}, "original": {}}
    for run in runs:
        if Spec(**run["spec"]) != selected:
            continue
        partition, seed = run["partition"], run["seed"]
        path = root / partition / selected.key / f"seed-{seed}"
        candles, meta, processor = load_environment(root, path, partition)
        env = CryptoTradingEnvV4(candles, processor, mode="validation",
                                 **{**meta["environment"], "episode_steps": 720})
        model = load_model(path / "final.zip", meta, env)
        cohort = groups["original" if partition == "original" else "development"]
        for start in env.evaluation_starts():
            initial, rows, _ = policy_episode(env, model, start)
            prices = pd.Series([initial["price"], *[row["price"] for row in rows]])
            vol = prices.pct_change().rolling(24).std(ddof=0) * np.sqrt(8760)
            previous = initial
            for index, row in enumerate(rows, 1):
                if pd.notna(vol.iloc[index]):
                    tag = "high" if vol.iloc[index] >= .55 else "low"
                    recorded = cohort.setdefault(tag, [])
                    recorded.append({
                        "time": row["timestamp"], "return": row["portfolio_value"] / previous["portfolio_value"] - 1,
                        "exposure": row["btc"] * row["price"] / row["portfolio_value"],
                        "fill": row["trade"] is not None,
                    })
                previous = row
    return {scope: {tag: {
        "distinct_hours": len({row["time"] for row in entries}), "seed_hours": len(entries),
        "mean_hourly_net_return": float(np.mean([row["return"] for row in entries])),
        "mean_exposure": float(np.mean([row["exposure"] for row in entries])),
        "fills_per_24_hours": 24 * float(np.mean([row["fill"] for row in entries])),
    } for tag, entries in values.items()} for scope, values in groups.items()}


def frozen_cadence_replay(root, selection, runs):
    """Hold the A-winner weights fixed while restricting decision opportunities."""
    base = Spec(**selection["A-turnover"]["winner"])
    rows = []
    for run in runs:
        if Spec(**run["spec"]) != base:
            continue
        partition, seed = run["partition"], run["seed"]
        path = root / partition / base.key / f"seed-{seed}"
        frame, metadata, processor = load_environment(root, path, partition)
        settings = {**metadata["environment"], "episode_steps": 720}
        hourly = CryptoTradingEnvV4(frame, processor, mode="validation", **settings)
        policy = load_model(path / "final.zip", metadata, hourly)
        episodes = {"1": run["final"]["episodes"]}
        for interval in (4, 12, 24):
            env = CryptoTradingEnvV4(frame, processor, mode="validation",
                                     **{**settings, "decision_hours": interval})
            episodes[str(interval)] = [metrics(*policy_episode(env, policy, start))
                                       for start in env.evaluation_starts()]
        rows.append({"partition": partition, "seed": seed, "intervals": episodes})
    return rows


def benchmark_histories(root, selected_spec):
    path = root / "original" / selected_spec.key / "seed-42"
    frame, meta, processor = load_environment(root, path, "original")
    settings = {**meta["environment"], "episode_steps": 720}
    env = CryptoTradingEnvV4(frame, processor, mode="validation", **settings)
    hourly = CryptoTradingEnvV1(frame, processor, mode="validation", episode_steps=720)
    model = load_model(path / "final.zip", meta, env)
    signals = benchmark_signals(frame)
    comparison = []
    for start in env.evaluation_starts():
        replay = benchmarks(hourly, start, signals)
        initial, rows, decisions = policy_episode(env, model, start)
        replay["Selected V4 seed 42"] = (initial, rows)
        allocation = metrics(initial, rows, decisions)["avg_btc_exposure"]
        replay["Exposure-matched (retrospective)"] = allocation_benchmark(
            hourly, start, selected_spec.interval, allocation,
        )
        comparison.append(replay)
    return comparison


def analyze(root, jobs, *, wait=False):
    selection_file = root / "selected.json"
    if wait:
        deadline = monotonic() + 2400
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            while not selection_file.exists() and monotonic() < deadline:
                ready = [path for path in root.glob("*/t*/seed-*/primary.json")
                         if not (path.parent / "extended_evaluation.json").exists()]
                if ready:
                    list(pool.map(payoff, [(root, path.parent) for path in ready]))
                else:
                    sleep(4)
    paths = sorted(root.glob("*/t*/seed-*/primary.json"))
    if not paths:
        raise ValueError("No completed V4 runs")
    selected = Spec(**read(selection_file))
    selection = read(root / "selection.json")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        runs = [normalize_decision_metrics(run)
                for run in pool.map(payoff, [(root, path.parent) for path in paths])]
    original = [run for run in runs if run["partition"] == "original"]
    development = [run for run in runs if run["partition"] != "original"]
    groups = {}
    for split, cohort in (("development", development), ("original", original)):
        groups[split] = {key: summarize_runs([row for row in cohort if Spec(**row["spec"]).key == key])
                         for key in sorted({Spec(**row["spec"]).key for row in cohort})}
    selected_dev = [run for run in development if Spec(**run["spec"]) == selected]
    selected_original = [run for run in original if Spec(**run["spec"]) == selected]
    comparison = benchmark_histories(root, selected)
    traditional = {name: [advanced_metrics(*episode[name]) for episode in comparison] for name in comparison[0]}
    folded_benchmarks = {}
    for partition in ("fold-1", "fold-2", "fold-3"):
        directory = root / partition / selected.key / "seed-42"
        frame, _, processor = load_environment(root, directory, partition)
        hourly = CryptoTradingEnvV1(frame, processor, mode="validation", episode_steps=720)
        signals = benchmark_signals(frame)
        traces = [benchmarks(hourly, start, signals) for start in hourly.evaluation_starts()]
        folded_benchmarks[partition] = {name: [advanced_metrics(*row[name]) for row in traces]
                                         for name in traces[0]}
    v3 = read(Path("models/ppo_v3/phase7/analysis/experiment_summary.json"))
    coverage = read(root / "folds/coverage.json")
    expected = {name: [(row["start"], row["end"]) for row in item["evaluation_windows"]]
                for name, item in coverage.items()}
    expected["original"] = [(row["start"], row["end"]) for row in v3["periods"]["720"]]
    for run in runs:
        periods = [(row["start_utc"], row["end_utc"]) for row in run["final"]["episodes"]]
        if periods != expected[run["partition"]]:
            raise ValueError("A run differs from its registered validation periods")
    old = v3["comparisons"]
    evolution = {
        "V1 matched": old["v1_matched_stats"]["720"]["return"]["mean"],
        "V2 10 pp": old["v2"]["10"]["seed_stats"]["final"]["720"]["return"]["mean"],
        "V3 V1-T2": v3["configurations"]["V1-T2"]["seed_stats"]["final"]["720"]["return"]["mean"],
        "V4 selected": groups["original"][selected.key]["return"]["mean"],
    }
    result = {
        "label": "Historical simulation — development and reused validation only",
        "protocol": read(root / "protocol.json"), "stages": selection, "selected": selected.key,
        "coverage": coverage, "runs": runs, "aggregate": groups,
        "regimes": {"development": chosen_regimes(selected_dev), "original": chosen_regimes(selected_original)},
        "traditional_original": traditional, "traditional_development": folded_benchmarks,
        "historical_progression_original": evolution,
        "smoke": read(root / "smoke/training_summary.json"),
        "frozen_cadence_replay": frozen_cadence_replay(root, selection, runs),
    }
    return result, comparison


def report(result):
    lines = [
        "# PPO V4 Phase 8 research report", "", "All results are historical simulations.", "",
        "## Protocol and selection", "", result["protocol"]["selection"], "",
        result["protocol"]["C"]["rule"],
        "At most 27 new development jobs were allowed for C. Exact duplicate setup, fold and seed cells "
        "reuse weights that were freshly initialized for that cell. The original validation split has been "
        "repeatedly used during development. It is secondary and was excluded from protocol selection.", "",
        "## Expanding chronological folds", "",
        "| Fold | Training start | Training end exclusive | Evaluation start | Evaluation end exclusive | Training missing hours | Evaluation missing hours |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for fold, item in result["coverage"].items():
        t, v = item["train"], item["validation"]
        lines.append(f"| {fold} | {t['start_utc_inclusive']} | {t['end_utc_exclusive']} | "
                     f"{v['start_utc_inclusive']} | {v['end_utc_exclusive']} | "
                     f"{len(item['training_missing'])} | {len(item['evaluation_missing'])} |")
    lines += ["", "Each normalizer is fitted on its fold's preceding training file only. "
              "Indicators warm up inside each evaluation partition. The JSON lists exact eligible episodes, "
              "missing candle opens, fit endpoints and normalizer hashes. Development evaluation windows are "
              "disjoint. Expanding training sets naturally include earlier folds' evaluation periods. "
              "Seeds reuse each fold's market history.", "",
              "## Attempted configurations", ""]
    for stage, data in result["stages"].items():
        lines += [f"### {stage}", "", f"Seed scope {', '.join(map(str, data['seeds']))}.", ""]
        full = stage.startswith(("A-", "B-"))
        lines += (["| Setting | Mean fixed-budget net return | Costs per episode | Turnover | Max drawdown | BTC exposure |",
                   "|---|---:|---:|---:|---:|---:|"] if full else
                  ["| Setting | Mean fixed-budget net return |", "|---|---:|"])
        for key, score in data["scores"].items():
            row = f"| {key} | {score:+.2%} |"
            if full:
                metrics = result["aggregate"]["development"][key]
                row += (f" ${metrics['total_cost']['mean']:.2f} | {metrics['turnover']['mean']:.2f}× | "
                        f"{metrics['max_drawdown']['mean']:.2%} | {metrics['avg_btc_exposure']['mean']:.2%} |")
            lines.append(row)
        label = "Descriptive leader" if stage == "Original-secondary" else "Selected setting"
        lines += ["", f"{label} is {Spec(**data['winner']).key}.", ""]
    lines += ["## Execution and budgets", "",
              "A Gymnasium step spans the configured decision interval. The action fills at the first next open, "
              "and intervening hours only mark holdings and drawdown. Shortened terminal intervals stop at the "
              "boundary. Rewards sum hourly shaped rewards with intra-interval weights gamma_hourly^offset. "
              "Each hourly shaped reward is 100 times the log net-equity ratio minus the turnover coefficient "
              "times actual filled notional divided by pre-trade opening equity. Drawdown stays in accounting "
              "and evaluation, with no drawdown penalty. "
              "PPO gamma and GAE lambda use gamma_hourly^hours and 0.95^hours. Interval-level GAE uses only "
              "decision-boundary value estimates. All study horizons are divisible by every interval. "
              "Hourly histories drive financial metrics. Requested training exposure is 100,000 hours per run, "
              "rounded up to full rollouts. These are replayed hours, with the same historical bars eligible for "
              "multiple training episodes. Equal decision budgets would change market exposure substantially. "
              "Matching market hours leaves different numbers of policy transitions and PPO updates by design.", "",
              "| Interval | Actual decisions per controlled run | Simulated hours |",
              "|---:|---:|---:|"]
    seen = set()
    for run in sorted(result["runs"], key=lambda row: row["spec"]["interval"]):
        h = run["spec"]["interval"]
        if h not in seen:
            lines.append(f"| {h} | {run['training']['actual_timesteps']:,} | {run['training']['simulated_market_hours']:,} |")
            seen.add(h)
    if "frozen_cadence_replay" in result:
        lines += ["", "### Restricting decisions with fixed policy weights", "",
                  "This replay uses the hourly A-winner weights and changes only when the policy may act. "
                  "Later actions can change through portfolio feedback. The comparison estimates the effect of "
                  "fewer decision opportunities for the same policy on these histories.", "",
                  "| Cohort | Hours per decision | Net return | Turnover | Fills/day |",
                  "|---|---:|---:|---:|---:|"]
        for scope in ("development", "original"):
            cohort = [cell for cell in result["frozen_cadence_replay"]
                      if (cell["partition"] == "original") == (scope == "original")]
            for interval in ("1", "4", "12", "24"):
                values = [mean_metrics(cell["intervals"][interval]) for cell in cohort]
                lines.append(f"| {scope} | {interval} | "
                             f"{np.mean([v['return'] for v in values]):+.2%} | "
                             f"{np.mean([v['turnover'] for v in values]):.2f}× | "
                             f"{np.mean([v['trades_per_day'] for v in values]):.2f} |")
    selected = result["selected"]
    lines += ["", f"Development selected **{selected}**.", "", "## Selected configuration by cohort", "",
              "| Cohort | Return mean | Median | Sample SD | Min | Max | Mean max DD | Mean costs | Mean turnover |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for scope in ("development", "original"):
        row = result["aggregate"][scope][selected]
        r = row["return"]
        lines.append(f"| {scope} | {r['mean']:+.2%} | {r['median']:+.2%} | {r['std']:.2%} | "
                     f"{r['min']:+.2%} | {r['max']:+.2%} | {row['max_drawdown']['mean']:.2%} | "
                     f"${row['total_cost']['mean']:.2f} | {row['turnover']['mean']:.2f}× |")
    lines += ["", "| Partition | Seed | Net return | Max drawdown | Costs | Turnover | Exposure |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for run in result["runs"]:
        if Spec(**run["spec"]).key != selected:
            continue
        row = mean_metrics(run["final"]["episodes"])
        lines.append(f"| {run['partition']} | {run['seed']} | {row['return']:+.2%} | "
                     f"{row['max_drawdown']:.2%} | ${row['total_cost']:.2f} | {row['turnover']:.2f}× | "
                     f"{row['avg_btc_exposure']:.2%} |")
    lines += ["", "### Frozen execution-cost sensitivity", "",
              "| Cohort | Zero costs | Standard | Double |", "|---|---:|---:|---:|"]
    selected_runs = [row for row in result["runs"] if Spec(**row["spec"]).key == selected]
    for scope in ("development", "original"):
        cells = [row for row in selected_runs if (row["partition"] == "original") == (scope == "original")]
        means = [np.mean([np.mean([episode["return"] for episode in row["cost_sensitivity"][str(cost)]])
                          for row in cells]) for cost in (0, 1, 2)]
        lines.append(f"| {scope} | " + " | ".join(f"{m:+.2%}" for m in means) + " |")
    lines += ["", "Changed trading costs can change later policy actions through portfolio observations.", "",
              "## Market regimes and timing diagnostics", "", result["protocol"]["regimes"],
              "Labels use the realized episode path and are analysis-only. The matched allocation is chosen "
              "retrospectively from the policy's average exposure and rebalanced daily with a five-point band.",
              "", "| Cohort | Regime | Distinct periods | PPO return | Matched return | BTC exposure | Fills per day |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for scope, regimes in result["regimes"].items():
        for name, row in regimes.items():
            m = row["means"]
            lines.append(f"| {scope} | {name} | {row['period_count']} | {m['return']:+.2%} | "
                         f"{m['matched_return']:+.2%} | {m['exposure']:.2%} | {m['trades_day']:.2f} |")
    if "intraperiod_volatility" in result:
        lines += ["", "### Supplementary within-episode volatility analysis", "",
                  "When whole episodes do not meet the 55% cutoff, this analysis separates individual hours by "
                  "trailing 24-hour annualized BTC volatility at the mark, using the same cutoff. "
                  "The first 23 hours of each episode are excluded. Labels are retrospective and did not enter selection.", "",
                  "| Cohort | Volatility bucket | Distinct hours | Mean hourly net return | BTC exposure | Fills per 24 hours |",
                  "|---|---|---:|---:|---:|---:|"]
        for scope, groups in result["intraperiod_volatility"].items():
            for name, row in groups.items():
                lines.append(f"| {scope} | {name} | {row['distinct_hours']} | {row['mean_hourly_net_return']:+.4%} | "
                             f"{row['mean_exposure']:.2%} | {row['fills_per_24_hours']:.2f} |")
    lines.extend(["", "### Comparator summary", "",
                  "| Cohort | Mean PPO net | Mean exposure-matched net | Same-clock random | Same-clock trend | Fixed 50% |",
                  "|---|---:|---:|---:|---:|---:|"])
    for scope in ("development", "original"):
        cohort = [run for run in selected_runs if (run["partition"] == "original") == (scope == "original")]
        comps = ("exposure_matched_retrospective", "random_same_clock",
                 "trailing_24h_trend_same_clock", "fixed_50_rebalanced")
        values = [np.mean([run["final"]["score"] for run in cohort])]
        values += [np.mean([np.mean([row[name]["return"] for row in run["diagnostic_benchmarks"]])
                            for run in cohort]) for name in comps]
        lines.append(f"| {scope} | " + " | ".join(f"{value:+.2%}" for value in values) + " |")
    flags = []
    for run in result["runs"]:
        for episode in run["final"]["episodes"]:
            flags_here = [name for field, name in (("near_cash", "near cash"),
                                                    ("near_constant_exposure", "near constant")) if episode[field]]
            if flags_here:
                flags.append(f"- {run['partition']}, {Spec(**run['spec']).key}, seed {run['seed']}, "
                             f"{episode['start_utc']} · {', '.join(flags_here)}.")
    lines += ["", "### Exposure-collapse flags", ""]
    lines += flags or ["No fixed-budget episode triggered a collapse flag."]
    lines += ["", "Traditional and same-clock benchmark metrics, each seed/fold result, diagnostic reward "
              "magnitudes, checkpoints and exposure-collapse flags are in [experiment_summary.json](experiment_summary.json). "
              "Holding duration measures contiguous hours with any BTC, including episode-censored spells. "
              "Cash collapse means mean BTC exposure ≤1% and near-constant exposure means hourly exposure SD ≤2 points. "
              "The reserved test dataset remained sealed. Shared market periods and overlapping expanding training "
              "histories limit inference.", ""]
    return "\n".join(lines)


def charts(output, result, comparison):
    def save(file, title, ylabel, draw, xlabel=""):
        fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
        draw(ax)
        ax.set(title=f"Historical simulation | {title}", ylabel=ylabel, xlabel=xlabel)
        ax.grid(alpha=.22)
        fig.savefig(output / f"{file}.png", dpi=140)
        plt.close(fig)

    def stage_plot(ax, stage, x, metric, scale=1):
        item = result["stages"][stage]
        rows = [(Spec(**spec), item["scores"][Spec(**spec).key]) for spec in item["candidates"]]
        ax.plot([getattr(spec, x) for spec, _ in rows],
                [scale * (score if metric == "selection" else result["aggregate"]["development"][spec.key][metric]["mean"])
                 for spec, score in rows], marker="o")

    for file, stage, attr, metric, scale, unit, x in (
        ("turnover_vs_return", "A-turnover", "turnover", "selection", 100, "Net return (%)", "Turnover coefficient"),
        ("turnover_vs_cost", "A-turnover", "turnover", "total_cost", 1, "Costs (USD)", "Turnover coefficient"),
        ("decision_frequency_vs_return", "B-interval", "interval", "selection", 100, "Net return (%)", "Decision interval (hours)"),
        ("decision_frequency_vs_turnover", "B-interval", "interval", "turnover", 1, "Turnover (× equity)", "Decision interval (hours)"),
        ("gamma_screening", "C-gamma-screen", "hourly_gamma", "selection", 100, "Net return (%)", "Hourly-equivalent gamma"),
        ("entropy_screening", "C-entropy-screen", "entropy", "selection", 100, "Net return (%)", "Entropy coefficient"),
    ):
        save(file, file.replace("_", " ").title(), unit,
             lambda ax, s=stage, a=attr, m=metric, c=scale: stage_plot(ax, s, a, m, c), x)

    selected = result["selected"]
    runs = [row for row in result["runs"] if Spec(**row["spec"]).key == selected]
    dev = [row for row in runs if row["partition"] != "original"]

    def folds(ax):
        for seed in sorted({row["seed"] for row in dev}):
            rows = sorted([row for row in dev if row["seed"] == seed], key=lambda row: row["partition"])
            ax.plot([row["partition"] for row in rows], [row["final"]["score"] * 100 for row in rows],
                    marker="o", label=f"Seed {seed}")
        ax.legend()

    save("development_folds", "Selected configuration across folds", "Net return (%)", folds)

    def seeds(ax):
        for scope, rows in (("Development", dev), ("Original", [r for r in runs if r["partition"] == "original"])):
            seeds = sorted({row["seed"] for row in rows})
            ax.plot([str(seed) for seed in seeds], [100 * np.mean([row["final"]["score"] for row in rows
                                                                 if row["seed"] == seed]) for seed in seeds],
                    marker="o", label=scope)
        ax.legend()

    save("random_seeds", "Selected configuration across seeds", "Net return (%)", seeds)

    def regimes(ax, metric):
        rows = result["regimes"]["development"]
        labels = list(rows)
        x = np.arange(len(labels))
        ax.bar(x - (0.18 if metric == "return" else 0), [rows[key]["means"][metric] * 100 for key in labels],
               width=.36, label="PPO")
        if metric == "return":
            ax.bar(x + .18, [rows[key]["means"]["matched_return"] * 100 for key in labels],
                   width=.36, label="Exposure-matched")
            ax.legend()
        ax.set_xticks(x, labels, rotation=12)

    save("market_regimes", "Development market regimes", "Net return (%)", lambda ax: regimes(ax, "return"))
    save("exposure_by_regime", "Market exposure by regime", "Mean BTC exposure (%)", lambda ax: regimes(ax, "exposure"))

    def equity(ax):
        for i, episode in enumerate(comparison):
            for j, (name, (initial, history)) in enumerate(episode.items()):
                rows = [initial, *history]
                ax.plot([row["timestamp"] for row in rows], [row["portfolio_value"] for row in rows],
                        color=f"C{j % 10}", linestyle="--" if j >= 10 else "-", label=name if not i else None)
        ax.legend(ncol=3, fontsize=8)

    save("portfolio_equity", "Selected V4 and benchmarks on original validation", "Equity (USD)", equity, "UTC")

    def costs(ax):
        for label, cohort in (("Development", dev), ("Original", [r for r in runs if r["partition"] == "original"])):
            means = [100 * np.mean([np.mean([row["return"] for row in run["cost_sensitivity"][str(cost)]])
                                     for run in cohort]) for cost in (0, 1, 2)]
            ax.plot(["Zero", "Standard", "Double"], means, marker="o", label=label)
        ax.legend()

    save("cost_sensitivity", "Selected frozen policy across cost scenarios", "Net return (%)", costs)
    old = result["historical_progression_original"]
    save("historical_progression", "Original validation from V1 through V4", "Net return (%)",
         lambda ax: ax.bar(list(old), [100 * value for value in old.values()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--wait", action="store_true", help="Evaluate completed jobs while training is running")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result, comparison = analyze(args.root, args.jobs, wait=args.wait)
    result["intraperiod_volatility"] = intraperiod_volatility(
        args.root, Spec(**read(args.root / "selected.json")), result["runs"],
    )
    output = args.root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    (output / "experiment_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "research_report.md").write_text(report(result))
    charts(output, result, comparison)
    print(result["selected"])


if __name__ == "__main__":
    main()

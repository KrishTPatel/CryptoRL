"""Validation-only recurrent evaluation, audited hourly replay and research charts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from old_versions.bitcoin.V5.evaluate_ppo_v5 import stats, timing, volatility
from old_versions.bitcoin.shared.phase5_validation import advanced_metrics, benchmark_signals, benchmarks, describe, target_episode
from old_versions.bitcoin.shared.phase8_folds import FOLDS
from old_versions.bitcoin.shared.phase8_metrics import allocation_benchmark, metrics, policy_episode
from old_versions.bitcoin.shared.recurrent_inference import RecurrentInference
from old_versions.bitcoin.V1.run_ppo_experiments import SEEDS
from old_versions.bitcoin.V4.run_ppo_v4 import ROOT as V4_ROOT
from old_versions.bitcoin.V5.run_ppo_v5 import ROOT as V5_ROOT
from old_versions.bitcoin.V6.run_ppo_v6 import ARCHITECTURES, EXTRA, ROOT, episode, load_model, setup
from old_versions.bitcoin.V1.trading_env_v1 import CryptoTradingEnvV1
from old_versions.bitcoin.V1.train_ppo import _write_json


def read(path):
    return json.loads(path.read_text())


def as_json(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def write_trace(stream, label, index, initial, hours, decisions):
    print(json.dumps({"scenario": label, "episode": index, "initial": initial,
                      "hours": hours, "decisions": decisions}, default=as_json, allow_nan=False), file=stream)


def evaluation(job):
    root, directory = job
    torch.set_num_threads(1)
    run = read(directory / "primary.json")
    name, partition = run["architecture"], run["partition"]
    params = directory / "feature-normalization.json"
    env, candles, processor = setup(root, partition, params)
    alternatives = {cost: setup(root, partition, params, cost=cost)[0] for cost in (0, 2)}
    hourly = CryptoTradingEnvV1(candles, processor, mode="validation", episode_steps=720)
    start_prices = candles.set_index("timestamp")["close"].pct_change(24)
    start_prices.index += pd.Timedelta(hours=1)
    final, best = (load_model(directory, name, label, env) for label in ("final", "best"))
    run.update(cost_sensitivity={str(cost): [] for cost in (0, 1, 2)},
               timing=[], volatility=[], comparators=[], memory={}, perturbations={})
    recurrent = ARCHITECTURES[name][1] is not None
    if recurrent:
        run["memory"] = {str(n): [] for n in (1, 6)}
    path = directory / "hourly_replays.jsonl.gz"
    temp = path.with_suffix(".partial")
    with gzip.open(temp, "wt", compresslevel=3, encoding="utf-8") as stream:
        for i, start in enumerate(env.evaluation_starts()):
            inputs = []
            if recurrent:
                state = RecurrentInference(final)

                def record(observation, step):
                    inputs.append(observation.copy())
                    return state.choose(observation, step)

                trace = policy_episode(env, final, start, choose=record)
            else:
                trace = episode(env, final, start)
            initial, rows, actions = trace
            financial = metrics(*trace)
            reference = run["final"]["episodes"][i]["return"]
            if not np.isclose(financial["return"], reference, atol=1e-12, rtol=0):
                raise ValueError("Recurrent replay differs from recorded return")
            write_trace(stream, "final-standard", i, *trace)
            write_trace(stream, "best-standard", i, *episode(env, best, start))
            run["cost_sensitivity"]["1"].append(financial)
            for cost, simulator in alternatives.items():
                replay = episode(simulator, final, start)
                write_trace(stream, f"final-cost-{cost}", i, *replay)
                run["cost_sensitivity"][str(cost)].append(metrics(*replay))
            run["timing"].append(timing(initial, rows))
            run["volatility"].append(volatility(initial, rows))
            rng = np.random.default_rng(run["seed"] + i)
            random = policy_episode(env, None, start, choose=lambda *_: rng.integers(3))
            matched = allocation_benchmark(hourly, start, 12, financial["avg_btc_exposure"])
            trend = target_episode(hourly, start, lambda row, step:
                                   float(start_prices.loc[row["timestamp"]] > 0) if step % 12 == 0 else None)
            write_trace(stream, "exposure-matched", i, *matched, None)
            write_trace(stream, "same-clock-random", i, *random)
            write_trace(stream, "same-clock-trend", i, *trend, None)
            run["comparators"].append({"exposure_matched": advanced_metrics(*matched),
                                       "same_clock_random": metrics(*random),
                                       "same_clock_trend": advanced_metrics(*trend)})
            for reset in (1, 6) if recurrent else ():
                alt = episode(env, final, start, reset_every=reset)
                write_trace(stream, f"memory-reset-{reset}", i, *alt)
                fixed = RecurrentInference(final, reset_every=reset)
                fixed_actions = [int(fixed.choose(obs, index)) for index, obs in enumerate(inputs)]
                alt_metrics = metrics(*alt)
                run["memory"][str(reset)].append({
                    "metrics": alt_metrics,
                    "fixed_input_action_change_rate": float(np.mean(np.array(fixed_actions) != actions)),
                    "closed_loop_action_change_rate": float(np.mean(np.array(alt[2]) != actions)),
                    "net_return_delta": alt_metrics["return"] - financial["return"],
                    "exposure_delta": alt_metrics["avg_btc_exposure"] - financial["avg_btc_exposure"],
                    "turnover_delta": alt_metrics["turnover"] - financial["turnover"],
                    "drawdown_delta": alt_metrics["max_drawdown"] - financial["max_drawdown"],
                })
    temp.replace(path)
    run["replays"] = str(path.relative_to(root))
    _write_json(directory / "extended_evaluation.json", run)
    print(f"Evaluated {partition}/{name}/{run['seed']}", flush=True)
    return run


def traditional(root, partition):
    env, candles, processor = setup(root, partition)
    hourly = CryptoTradingEnvV1(candles, processor, mode="validation", episode_steps=720)
    signals = benchmark_signals(candles)
    traces = [benchmarks(hourly, start, signals) for start in env.evaluation_starts()]
    path = root / partition / "traditional_replays.jsonl.gz"
    with gzip.open(path, "wt", compresslevel=3, encoding="utf-8") as stream:
        for i, group in enumerate(traces):
            for name, run in group.items():
                write_trace(stream, name, i, *run, None)
    return {name: [advanced_metrics(*group[name]) for group in traces] for name in traces[0]}, traces


def memory_stats(runs):
    keys = ("fixed_input_action_change_rate", "closed_loop_action_change_rate", "net_return_delta",
            "exposure_delta", "turnover_delta", "drawdown_delta")
    return {reset: {key: describe([float(np.mean([ep[key] for ep in run["memory"][reset]]))
                                  for run in runs]) for key in keys} for reset in runs[0]["memory"]}


def analyze(root, jobs):
    selection = read(root / "selection.json")
    paths = [root / partition / name / f"seed-{seed}"
             for partition in (*FOLDS, "original", *EXTRA) for name in ARCHITECTURES for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        runs = list(pool.map(evaluation, [(root, path) for path in paths]))
    result = {"protocol": read(root / "protocol.json"), "coverage": read(root / "coverage.json"),
              "selection": selection, "runs": runs, "aggregate": {}, "traditional": {}}
    for scope, partitions in (("development", tuple(FOLDS)), ("original", ("original",)), ("extra", tuple(EXTRA))):
        groups = {}
        for name in ARCHITECTURES:
            group = [run for run in runs if run["architecture"] == name and run["partition"] in partitions]
            groups[name] = {**stats(group), "memory": memory_stats(group),
                            "duration_seconds": describe([run["training"]["duration_seconds"] for run in group])}
        result["aggregate"][scope] = groups
    selected = selection["selected"]
    for partition in (*FOLDS, *EXTRA, "original"):
        result["traditional"][partition], traces = traditional(root, partition)
    for name in ARCHITECTURES:
        path = root / "original" / name / "seed-42"
        env, _, _ = setup(root, "original")
        model = load_model(path, name, env=env)
        for start, group in zip(env.evaluation_starts(), traces):
            initial, rows, _ = episode(env, model, start)
            group[name] = (initial, rows)
    v4 = read(V4_ROOT / "analysis/experiment_summary.json")
    v5 = read(V5_ROOT / "analysis/experiment_summary.json")
    result["historical_references"] = {
        "progression": v4["historical_progression_original"],
        "V4": {"development": v4["aggregate"]["development"][v4["selected"]]["return"]["mean"],
               "original": v4["historical_progression_original"]["V4 selected"]},
        **{f"V5 {name}": {scope: v5["aggregate"][scope][name]["final"]["return"]["mean"]
                            for scope in ("development", "original")} for name in ("Control", "MT3")},
    }
    result["smoke"] = {name: read(root / "smoke" / name / "seed-42" / "training_summary.json") for name in ("R1", "R2")}
    return result, traces


def report(data):
    lines = ["# PPO V6 Phase 10 recurrent architecture research", "",
             "All results are historical simulations. " + data["protocol"]["selection"], "",
             "## Architecture and protocol", "",
             "Every model sees the same 269 hourly features and portfolio fields, uses V1 actions and the "
             "selected V4 12-hour clock, and trains on the same starts within each partition. Each recurrent "
             "branch applies one LSTM directly to the observation, then two 64-unit Tanh layers. Actor and critic "
             "have separate LSTMs. Inference carries the actor's hidden and cell arrays, each shaped "
             "(1, environments, hidden size), with a Boolean episode-start mask per environment. "
             "Independent episodes and checkpoint inference begin from zeros. Backward replay seeks must "
             "reconstruct state from the episode start or a verified snapshot.", "",
             "| Architecture | Actor and critic hidden widths | LSTM size per branch | Trainable parameters |",
             "|---|---|---:|---:|"]
    for name, (width, hidden) in ARCHITECTURES.items():
        item = next(run for run in data["runs"] if run["architecture"] == name)["training"]
        lines.append(f"| {name} | {width} × {width} | {hidden or '—'} | {item['parameter_count']:,} |")
    lines += ["", "MLP-Large is 560 parameters below R2, the nearest symmetric two-layer width. "
              "The recurrent branches change routing as well as adding memory, so this capacity match is approximate.", "",
              "All controlled runs collect 192 decisions per rollout with 64 valid-item minibatches and "
              "10 epochs per rollout. The 8,448-decision budget gives 44 rollouts, 440 epoch passes and "
              "1,320 optimizer steps per run. Feedforward minibatches shuffle transitions. Recurrent minibatches "
              "preserve sequence order inside a cyclic rotation and split at episode, environment and minibatch "
              "boundaries. Sequences contain 1–64 real transitions, with saved recurrent start states and masked "
              "padding. Nominal episode length is 120 decisions (1,440 market hours). Rollout-boundary continuation "
              "restores optimizer, trading state, RNG, episode masks and both actor and critic recurrent states.", "",
              "The additional fold evaluates November 1, 2024 through January 24, 2025 exclusive. Fresh models "
              "only train on preceding observations and use a training-fitted normalizer. Its outcomes and original "
              "validation are secondary. This period was inside broader historical training histories in earlier phases, "
              "so it is additional chronological evidence rather than an untouched holdout. Primary periods have "
              "already been reused for several research decisions.", "",
              "## Architecture results", "",
              "| Cohort | Architecture | Mean final | Median | Seed–fold SD | Range | Mean scheduled best | Zero costs | Double costs | Costs | Turnover |",
              "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for scope, group in data["aggregate"].items():
        for name, row in group.items():
            ret = row["final"]["return"]
            m = row["final"]
            lines.append(f"| {scope} | {name} | {ret['mean']:+.2%} | {ret['median']:+.2%} | {ret['std']:.2%} | "
                         f"{ret['min']:+.2%} to {ret['max']:+.2%} | {row['best']['return']['mean']:+.2%} | "
                         f"{row['sensitivity']['0']['mean']:+.2%} | {row['sensitivity']['2']['mean']:+.2%} | "
                         f"${m['total_cost']['mean']:.2f} | {m['turnover']['mean']:.2f}× |")
    selected = data["selection"]["selected"]
    lines += ["", f"Development selected **{selected}**. Scheduled best-checkpoint scores reuse the same "
              "evaluation periods and are reported separately.", "",
              "| Partition | Architecture | Seed | Decisions | Market hours | Training seconds | Final | Scheduled best |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for run in data["runs"]:
        train = run["training"]
        lines.append(f"| {run['partition']} | {run['architecture']} | {run['seed']} | {train['actual_timesteps']:,} | "
                     f"{train['simulated_market_hours']:,} | {train['duration_seconds']:.2f} | "
                     f"{run['final']['score']:+.2%} | {run['best']['score']:+.2%} |")
    lines += ["", "## Frozen memory perturbations", "",
              "Reset periods are one decision (12 hours) and six decisions (72 hours). Fixed-input action changes "
              "hold the observed portfolio path constant. Closed-loop changes allow actions to affect later portfolio "
              "observations, so these two rates answer different questions. Changes below are reset minus persistent.",
              "", "| Cohort | Architecture | Reset decisions | Fixed-input action changes | Closed-loop action changes | Return change | Exposure change | Turnover change | Drawdown change |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scope, group in data["aggregate"].items():
        for name in ("R1", "R2"):
            for reset, row in group[name]["memory"].items():
                m = lambda key: row[key]["mean"]
                lines.append(f"| {scope} | {name} | {reset} | {m('fixed_input_action_change_rate'):.2%} | "
                             f"{m('closed_loop_action_change_rate'):.2%} | {m('net_return_delta'):+.2%} | "
                             f"{m('exposure_delta'):+.2%} | {m('turnover_delta'):+.2f}× | {m('drawdown_delta'):+.2%} |")
    lines += ["", "## Timing and cost-matched comparisons", "",
              "| Cohort | Architecture | Exposure rising / falling / sideways | Exposure high / low vol | Exposure change vs forward BTC 12h / 24h / 72h | Matched exposure return | Same-clock random | Same-clock trend |",
              "|---|---|---|---|---|---:|---:|---:|"]
    for scope, group in data["aggregate"].items():
        for name, row in group.items():
            ex = [row["regimes"].get(tag, {}).get("exposure") for tag in ("rising", "falling", "sideways")]
            vol = [row["volatility"][tag]["exposure"] for tag in ("high", "low")]
            corr = [row["timing"][str(hour)]["change"]["pooled"] for hour in (12, 24, 72)]
            show = lambda values, fmt: " / ".join("—" if v is None else format(v, fmt) for v in values)
            b = row["comparators"]
            lines.append(f"| {scope} | {name} | {show(ex, '.1%')} | {show(vol, '.1%')} | "
                         f"{show(corr, '+.3f')} | {b['exposure_matched']['mean']:+.2%} | "
                         f"{b['same_clock_random']['mean']:+.2%} | {b['same_clock_trend']['mean']:+.2%} |")
    lines += ["", "The direction labels use episode BTC returns of at least +5% or at most −5%. The hourly "
              "volatility label uses trailing 24-hour BTC volatility annualized at a 55% cutoff. Correlations "
              "use future returns only in retrospective evaluation. Horizon observations overlap and share "
              "historical paths across seeds. Changing costs can change later portfolio observations.", "",
              "| Cohort | Architecture | Near-cash final episodes | Nearly constant-exposure final episodes |",
              "|---|---|---:|---:|"]
    for scope, group in data["aggregate"].items():
        for name in group:
            episodes = [row for run in data["runs"] if run["architecture"] == name
                        and (run["partition"] in FOLDS if scope == "development" else
                             run["partition"] == "original" if scope == "original" else run["partition"] in EXTRA)
                        for row in run["final"]["episodes"]]
            lines.append(f"| {scope} | {name} | {sum(e['near_cash'] for e in episodes):.0f}/{len(episodes)} | "
                         f"{sum(e['near_constant_exposure'] for e in episodes):.0f}/{len(episodes)} |")
    lines += ["", "Near cash means average BTC exposure ≤1%. Near constant means hourly exposure SD ≤2 percentage points.", "",
              "## Benchmarks and historical references", "",
              "| Strategy | Development | Original | Extra |", "|---|---:|---:|---:|"]
    for name, values in data["traditional"]["original"].items():
        dev = [row["return"] for fold in FOLDS for row in data["traditional"][fold][name]]
        extra = [row["return"] for fold in EXTRA for row in data["traditional"][fold][name]]
        lines.append(f"| {name} | {np.mean(dev):+.2%} | {np.mean([row['return'] for row in values]):+.2%} | {np.mean(extra):+.2%} |")
    for name in ("V4", "V5 Control", "V5 MT3"):
        value = data["historical_references"][name]
        lines.append(f"| {name} historical | {value['development']:+.2%} | {value['original']:+.2%} | — |")
    lines += ["", "V4 uses full coverage. V5 feature configurations used restricted common starts and are "
              "historical references. Individual metrics, timelines and per-episode comparator results are "
              "in [experiment_summary.json](experiment_summary.json). Gzipped hourly replays contain marked "
              "equity, portfolio state and actual trades for final and best models, cost scenarios, and "
              "memory perturbations. The reserved test set remained sealed.", ""]
    return "\n".join(lines)


def charts(path, result, traces):
    names = list(ARCHITECTURES)
    dev, original = (result["aggregate"][scope] for scope in ("development", "original"))
    selected = result["selection"]["selected"]

    def save(name, y, draw, x=""):
        fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
        draw(ax)
        ax.set(title="Historical simulation | " + name.replace("_", " ").title(), ylabel=y, xlabel=x)
        ax.grid(alpha=.2)
        fig.savefig(path / f"{name}.png", dpi=140)
        plt.close(fig)

    for file, group in (("architecture_development", dev), ("architecture_original", original)):
        save(file, "Net return (%)", lambda ax, g=group: ax.bar(
            names, [100*g[n]["final"]["return"]["mean"] for n in names],
            yerr=[100*g[n]["final"]["return"]["std"] for n in names], capsize=4,
        ))
    def scatter(ax, parameter=False):
        for name in names:
            runs = [row for row in result["runs"] if row["architecture"] == name and row["partition"] in FOLDS]
            ax.scatter([r["training"]["parameter_count" if parameter else "duration_seconds"] for r in runs],
                       [100*r["final"]["score"] for r in runs], label=name)
        ax.legend()

    save("parameter_count_vs_performance", "Net return (%)", lambda ax: scatter(ax, True), "Parameters")
    save("training_time_vs_performance", "Net return (%)", scatter, "Elapsed seconds")

    def folds(ax):
        for name in names:
            for seed in SEEDS:
                rows = [next(r for r in result["runs"] if r["architecture"] == name
                             and r["partition"] == fold and r["seed"] == seed) for fold in FOLDS]
                ax.plot(list(FOLDS), [100*r["final"]["score"] for r in rows], marker="o",
                        alpha=.65, label=f"{name} {seed}")
        ax.legend(ncol=3, fontsize=8)

    save("folds_and_seeds", "Net return (%)", folds)

    def memory(ax):
        for name in ("R1", "R2"):
            row = dev[name]["memory"]
            ax.plot(("Persistent", "Reset each", "Reset every six"),
                    [100*dev[name]["final"]["return"]["mean"],
                     100*(dev[name]["final"]["return"]["mean"] + row["1"]["net_return_delta"]["mean"]),
                     100*(dev[name]["final"]["return"]["mean"] + row["6"]["net_return_delta"]["mean"])],
                    marker="o", label=name)
        ax.legend()

    save("memory_reset", "Development net return (%)", memory)

    def costs(ax):
        for name in names:
            ax.plot(("Zero", "Standard", "Double"),
                    [100*dev[name]["sensitivity"][str(cost)]["mean"] for cost in (0, 1, 2)], marker="o", label=name)
        ax.legend()

    save("transaction_cost_sensitivity", "Development net return (%)", costs)

    def exposure(ax):
        for i, tag in enumerate(("rising", "falling", "sideways")):
            ax.bar(np.arange(len(names))+(i-1)*.25, [100*dev[n]["regimes"][tag]["exposure"] for n in names],
                   width=.25, label=tag)
        ax.set_xticks(range(len(names)), names)
        ax.legend()

    save("regime_exposure", "BTC exposure (%)", exposure)

    def forward(ax):
        for name in names:
            ax.plot((12, 24, 72), [dev[name]["timing"][str(h)]["exposure"]["pooled"] for h in (12, 24, 72)],
                    marker="o", label=name)
        ax.legend()
        ax.axhline(0, color=".4", linewidth=.7)

    save("exposure_forward_returns", "Pearson correlation", forward, "Horizon (hours)")

    def trajectory(ax, key, scale):
        for i, group in enumerate(traces):
            for j, (name, (initial, rows)) in enumerate(group.items()):
                if key == "drawdown" and name not in names:
                    continue
                values = [initial, *rows]
                ax.plot([r["timestamp"] for r in values], [scale*r[key] for r in values],
                        color=f"C{j % 10}", linestyle="--" if j >= 10 else "-", label=name if not i else None)
        ax.legend(ncol=3, fontsize=8)

    save("portfolio_equity", "Equity (USD)", lambda ax: trajectory(ax, "portfolio_value", 1), "UTC")
    save("drawdown", "Drawdown (%)", lambda ax: trajectory(ax, "drawdown", 100), "UTC")

    def turnover(ax):
        x = np.arange(len(names))
        ax.bar(x-.18, [dev[n]["final"]["turnover"]["mean"] for n in names], .36, label="Turnover")
        right = ax.twinx()
        right.bar(x+.18, [dev[n]["final"]["total_cost"]["mean"] for n in names], .36, color="C1", label="Costs")
        right.set_ylabel("Costs (USD)")
        ax.set_xticks(x, names)
        ax.legend(loc="upper left")
        right.legend(loc="upper right")

    save("turnover_and_costs", "Turnover (× equity)", turnover)
    history = {**result["historical_references"]["progression"],
               "V5 MT3": result["historical_references"]["V5 MT3"]["original"],
               "V6 selected": original[selected]["final"]["return"]["mean"]}
    save("historical_progression", "Original validation return (%)",
         lambda ax: ax.bar(list(history), [100*v for v in history.values()]))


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

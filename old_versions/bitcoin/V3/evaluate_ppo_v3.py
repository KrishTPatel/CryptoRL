"""Evaluate Phase 7 reward experiments using validation-only financial metrics."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, sleep

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import torch

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_validation_partition
from old_versions.bitcoin.V1.evaluate_ppo import run_episode
from old_versions.bitcoin.V2.evaluate_ppo_v2 import ROOT as V2_ROOT, read
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.phase5_validation import (
    LENGTHS, PRIMARY, advanced_metrics, benchmark_signals, benchmarks, describe, mean_metrics,
    seed_statistics,
)
from old_versions.bitcoin.V1.run_ppo_experiments import SEEDS
from old_versions.bitcoin.V3.run_ppo_v3 import CONFIGURATIONS, ROOT, configuration
from old_versions.bitcoin.V1.trading_env_v1 import CryptoTradingEnvV1
from old_versions.bitcoin.V2.trading_env_v2 import CryptoTradingEnvV2


REWARD_FIELDS = ("base_return_reward", "turnover_penalty", "drawdown_penalty", "shaped_reward")


def load_v3(path, metadata, env):
    """Reject checkpoints with incompatible action, observation, or training reward semantics."""
    model = PPO.load(path, env=env, device="cpu")
    expected = {key: metadata[key] for key in
                ("environment_version", "environment", "reward_configuration")}
    version = "v2" if isinstance(env, CryptoTradingEnvV2) else "v1"
    actual_reward = vars(env.reward_model) if env.reward_model is not None else None
    if (metadata["model_version"] != "ppo_v3" or expected["environment_version"] != version
            or expected["reward_configuration"] != actual_reward
            or expected != getattr(model, "reward_experiment_signature", None)):
        raise ValueError("Checkpoint reward or environment metadata differs")
    saved = expected["environment"]
    for key in ("initial_cash", "transaction_fraction", "rebalance_threshold", "fee", "slippage"):
        if key in saved and saved[key] != getattr(env, key):
            raise ValueError(f"Checkpoint environment parameter differs: {key}")
    return model


def reward_diagnostics(frame, *, include_distribution=True):
    base = frame["base_return_reward"].to_numpy()
    turnover = frame["turnover_penalty"].to_numpy()
    drawdown = frame["drawdown_penalty"].to_numpy()
    shaped = frame["shaped_reward"].to_numpy()
    positive = base > 0
    diagnostics = {
        "mean_abs_base_return_reward": float(np.abs(base).mean()),
        "mean_turnover_penalty": float(turnover.mean()),
        "mean_drawdown_penalty": float(drawdown.mean()),
        "mean_shaped_reward": float(shaped.mean()),
        "penalties_exceed_positive_reward_share": float(((turnover[positive] + drawdown[positive])
                                                        > base[positive]).mean()) if positive.any() else None,
        "positive_reward_steps": int(positive.sum()),
    }
    if include_distribution:
        diagnostics["shaped_reward_quantiles"] = {
            str(q): float(np.quantile(shaped, q)) for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)
        }
    return diagnostics


def episode_statistics(initial, rows):
    result = advanced_metrics(initial, rows)
    frame = pd.DataFrame(rows)
    result.update(reward_diagnostics(frame, include_distribution=False))
    exposure = frame.btc * frame.price / frame.portfolio_value
    fills = frame.loc[frame.executed_notional.gt(0), "executed_notional"]
    result.update({
        "average_transaction_notional": float(fills.mean()) if len(fills) else 0.0,
        "time_in_cash": float(exposure.le(1e-8).mean()),
        "near_cash": float(exposure.mean() <= .01),
        "exposure_std": float(exposure.std(ddof=0)),
        "near_constant_exposure": float(exposure.std(ddof=0) <= .02),
        "mean_abs_target_change": float(frame.target_allocation.diff().abs().dropna().mean())
                                  if "target_allocation" in frame and len(frame) > 1 else None,
        "dominant_target_share": float(frame.target_action.value_counts(normalize=True).iloc[0])
                                 if "target_action" in frame else None,
        **{f"sum_{key}": float(frame[key].sum()) for key in REWARD_FIELDS},
    })
    return result


def evaluate(model, env):
    traces = [run_episode(env, lambda obs, _: model.predict(obs, deterministic=True)[0], start)
              for start in env.evaluation_starts()]
    rows = [episode_statistics(*trace) for trace in traces]
    return {"episodes": rows, "mean": mean_metrics(rows)}, traces


def training_diagnostics(directory, actual_steps):
    files = sorted(directory.glob("logs*/reward_steps.csv.gz"))
    rows = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    rows = rows.drop_duplicates("step", keep="last").sort_values("step")
    rows = rows.loc[rows.step.le(actual_steps)]
    if not np.array_equal(rows.step.to_numpy(), np.arange(1, actual_steps + 1)):
        raise ValueError(f"Missing step diagnostics in {directory}")
    columns = [*REWARD_FIELDS, "executed_turnover", "drawdown_increase", "step_fee", "step_slippage", "executed_notional"]
    if not np.isfinite(rows[columns].to_numpy()).all():
        raise ValueError(f"Non-finite training reward logs in {directory}")
    diagnostics = reward_diagnostics(rows)
    diagnostics["steps"] = len(rows)
    diagnostics["component_totals"] = {key: float(rows[key].sum()) for key in columns}
    diagnostics["shaped_reward_histogram"] = histogram(rows.shaped_reward.to_numpy())
    diagnostics["reward_component_histograms"] = {
        key: histogram(rows[key].to_numpy(), (0, 1) if key.endswith("penalty") else (-4, 4))
        for key in REWARD_FIELDS
    }
    episodes = rows.groupby("episode", sort=True).agg(
        **{key: (key, "sum") for key in columns},
        steps=("step", "count"), completed=("episode_finished", "max"),
        final_equity=("portfolio_value", "last"), max_drawdown=("drawdown", "max"),
    )
    episodes.to_csv(directory / "training_reward_episodes.csv")
    progress = pd.concat([pd.read_json(path, lines=True) for path in
                          sorted(directory.glob("logs*/progress.json")) if path.stat().st_size])
    progress = progress.drop_duplicates("time/total_timesteps", keep="last").sort_values("time/total_timesteps")
    keys = ("policy_gradient_loss", "value_loss", "approx_kl", "clip_fraction", "explained_variance", "entropy")
    diagnostics["optimizer"] = {key: describe(progress[f"train/{key}"].dropna().tolist()) for key in keys}
    diagnostics["optimizer_last"] = {key: float(progress[f"train/{key}"].iloc[-1]) for key in keys}
    return diagnostics, episodes.reset_index()


def histogram(values, limits=(-4, 4)):
    counts, edges = np.histogram(values, bins=81, range=limits)
    return {"edges": edges.tolist(), "counts": counts.tolist(),
            "below": int((values < limits[0]).sum()), "above": int((values > limits[1]).sum())}


def replay(root, reference_root, splits, *, wait=False):
    torch.set_num_threads(1)
    reference = read(reference_root / "analysis/experiment_summary.json")
    v2meta = read(reference_root / "threshold-10-seed-42/metadata.json")
    spec = read(splits / "manifest.json")["partitions"]["validation"]
    if spec != v2meta["dataset"]["validation"]:
        raise ValueError("Validation snapshot differs from the Phase 6 reference")
    candles = load_validation_partition(splits)
    groups, trace_map, training_traces = {}, {}, {}
    for name, (version, _, _) in CONFIGURATIONS.items():
        models = {}
        cls = CryptoTradingEnvV2 if version == "v2" else CryptoTradingEnvV1
        for seed in SEEDS:
            path = root / f"{name}-seed-{seed}"
            summary = path / "training_summary.json"
            if wait and not summary.exists():
                print(f"Waiting for {path.name} training", flush=True)
                deadline = monotonic() + 600
                while not summary.exists() and monotonic() < deadline:
                    sleep(3)
            meta, train_info = read(path / "metadata.json"), read(summary)
            config = configuration(name, seed)
            params = path / "feature-normalization.json"
            if (meta["dataset"]["validation"] != spec
                    or meta["dataset"]["train"] != v2meta["dataset"]["train"]
                    or sha256(params.read_bytes()).hexdigest() != v2meta["normalization_sha256"]
                    or meta["normalization_sha256"] != v2meta["normalization_sha256"]
                    or meta["reward_configuration"] != config.reward_config
                    or any(meta["environment"][key] != v2meta["environment"][key]
                           for key in ("episode_steps", "initial_cash", "fee", "slippage"))):
                raise ValueError(f"Incompatible run artifacts: {path}")
            settings = meta["environment"]
            if seed == SEEDS[0]:
                processor = FeatureProcessor.load(params)
                envs = {length: cls(candles, processor, mode="validation",
                                    **{**settings, "episode_steps": length}) for length in LENGTHS}
                for length, env in envs.items():
                    periods = reference["periods"][str(length)]
                    if [stamp.isoformat() for stamp in env.evaluation_starts()] != [row["start"] for row in periods]:
                        raise ValueError("Validation windows differ from the reference")
                sensitivity = {str(cost): cls(candles, processor, mode="validation", **{
                    **settings, "episode_steps": PRIMARY,
                    "fee": settings["fee"] * cost, "slippage": settings["slippage"] * cost,
                }) for cost in (0, 2)}
            diagnostics, episode_log = training_diagnostics(path, train_info["actual_timesteps"])
            training_traces[name, seed] = episode_log
            results = {}
            for label in ("final", "best"):
                model = load_v3(path / f"{label}.zip", meta, envs[PRIMARY])
                evaluated = {}
                for length, env in envs.items():
                    evaluated[str(length)], traces = evaluate(model, env)
                    if length == PRIMARY and label == "best":
                        trace_map[name, seed] = traces
                costs = {cost: evaluate(model, env)[0] for cost, env in sensitivity.items()}
                costs["1"] = evaluated[str(PRIMARY)]
                results[label] = {"steps": model.num_timesteps, "lengths": evaluated, "sensitivity": costs}
            if not np.isclose(results["best"]["lengths"]["720"]["mean"]["return"],
                              train_info["best_mean_validation_return"], rtol=0, atol=1e-10):
                raise ValueError(f"Selected checkpoint does not reproduce the validation score: {path}")
            models[str(seed)] = {"training": train_info, "reward_diagnostics": diagnostics, "models": results}
            (path / "evaluation.json").write_text(json.dumps(models[str(seed)], indent=2, allow_nan=False) + "\n")
            print(f"Evaluated {path.name}", flush=True)
        groups[name] = {
            "runs": models,
            "seed_stats": {label: {str(length): seed_statistics([
                row["models"][label]["lengths"][str(length)]["mean"] for row in models.values()
            ]) for length in LENGTHS} for label in ("final", "best")},
            "sensitivity_stats": {label: {cost: seed_statistics([
                row["models"][label]["sensitivity"][cost]["mean"] for row in models.values()
            ]) for cost in ("0", "1", "2")} for label in ("final", "best")},
        }
    winner = max(((name, int(seed), row["training"]["best_step"], row["training"]["best_mean_validation_return"])
                  for name, config in groups.items() for seed, row in config["runs"].items()),
                 key=lambda item: (item[3], -item[2], -item[1]))
    compare_env = CryptoTradingEnvV1(candles, processor, mode="validation", episode_steps=PRIMARY)
    signals = benchmark_signals(candles)
    comparison = [benchmarks(compare_env, start, signals) for start in compare_env.evaluation_starts()]
    for episode, trace in zip(comparison, trace_map[winner[0], winner[1]]):
        episode["Selected V3"] = trace
    return {
        "label": "Historical simulations — validation only", "configurations": groups,
        "winner": dict(zip(("config", "seed", "steps", "return"), winner)),
        "periods": reference["periods"], "overlaps": reference["overlaps"],
        "comparisons": {
            "v1_matched": reference["v1_100k_matched"], "v1_matched_stats": reference["v1_100k_stats"],
            "v1_matched_sensitivity": reference["v1_100k_sensitivity"],
            "v1_selected": reference["v1_selected"], "v1_selected_summary": reference["v1_selected_summary"],
            "v2": {key: {field: group[field] for field in
                        ("seed_stats", "sensitivity_seed_stats", "random_target_seed_stats", "random_targets")}
                   for key, group in reference["v2"].items()},
            "v2_selected": reference["winner"],
            "v2_selected_metrics": reference["v2"][str(reference["winner"]["threshold_pct"])]["runs"][
                str(reference["winner"]["seed"])]["models"]["best"],
            "traditional": reference["traditional_benchmarks"],
        },
        "smoke": read(root / "smoke-td1-seed-42/training_summary.json"),
    }, comparison, training_traces


def research_report(result):
    configs = result["configurations"]
    references = result["comparisons"]
    winner = result["winner"]
    selected = configs[winner["config"]]["runs"][str(winner["seed"])]["models"]["best"]["lengths"]["720"]["mean"]
    lines = [
        "# PPO V3 Phase 7 research report", "", "Historical simulations on validation data.", "",
        "## Protocol and reward", "",
        "Hourly base reward is 100 × ln(next-close equity / previous-close equity). Turnover is executed "
        "quantity × fill price divided by opening portfolio equity before the order. Turnover and drawdown "
        "are fractions. The shaped reward subtracts λT × turnover and λD × max(0, next drawdown − previous "
        "drawdown). Fees and slippage are in equity once. Penalties only affect training reward. For scale, "
        "a 10% fill with λT = 0.50 costs 0.05 reward units. A one-point drawdown increase with λD = 5 "
        "also costs 0.05 units.", "",
        "Training used fresh weights and unchanged PPO hyperparameters with 1,440-hour training episodes. "
        "The control was retrained so it has the same reward telemetry and execution code as the shaped runs. "
        "Selection used mean actual net return across four fixed 720-hour episodes. Secondary seven 360-hour "
        "episodes and one 1,440-hour episode are reported separately. Cross-length overlaps are listed in the JSON. "
        "Shared histories across seeds and versions provide descriptive comparisons.", "",
        "| Configuration | λT | λD | Seed | Steps | Duration (s) | Final return | Best step | Best return |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in configs.items():
        _, turnover, drawdown = CONFIGURATIONS[name]
        for seed, run in group["runs"].items():
            train = run["training"]
            final = run["models"]["final"]["lengths"]["720"]["mean"]
            lines.append(f"| {name} | {turnover:.2f} | {drawdown:.2f} | {seed} | {train['actual_timesteps']:,} | "
                         f"{train['duration_seconds']:.2f} | {final['return']:+.2%} | "
                         f"{train['best_step']:,} | {train['best_mean_validation_return']:+.2%} |")
    lines += ["", f"The best scheduled checkpoint was {winner['config']}, seed {winner['seed']} at "
              f"{winner['steps']:,} steps with {winner['return']:+.2%} net return.", "",
              "## Fixed-budget results", "",
              "| Configuration | Net return | Seed median | Sample SD | Seed range | Mean max DD | Sharpe | Costs | Turnover | Avg BTC | Avg fill | Cash hours |",
              "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, group in configs.items():
        m = group["seed_stats"]["final"]["720"]
        r = m["return"]
        sharpe = f"{m['sharpe']['mean']:.2f}" if m["sharpe"]["mean"] is not None else "undefined"
        lines.append(f"| {name} | {r['mean']:+.2%} | {r['median']:+.2%} | {r['std']:.2%} | "
                     f"{r['min']:+.2%} to {r['max']:+.2%} | {m['max_drawdown']['mean']:.2%} | "
                     f"{sharpe} | ${m['total_cost']['mean']:.2f} | {m['turnover']['mean']:.2f}× | "
                     f"{m['avg_btc_exposure']['mean']:.2%} | ${m['average_transaction_notional']['mean']:.2f} | "
                     f"{m['time_in_cash']['mean']:.2%} |")
    lines += ["", "## Matched comparisons", ""]
    for control, changed in (("Control", "T3"), ("Control", "D1"), ("T2", "TD1"), ("T2", "V1-T2")):
        a, b = (configs[name]["seed_stats"]["final"]["720"] for name in (control, changed))
        lines.append(f"- {control} → {changed} · mean net return {a['return']['mean']:+.2%} to "
                     f"{b['return']['mean']:+.2%}, max drawdown {a['max_drawdown']['mean']:.2%} to "
                     f"{b['max_drawdown']['mean']:.2%}, costs ${a['total_cost']['mean']:.2f} to "
                     f"${b['total_cost']['mean']:.2f}, and BTC exposure {a['avg_btc_exposure']['mean']:.2%} "
                     f"to {b['avg_btc_exposure']['mean']:.2%}.")
    lines += ["", "A near-cash episode has mean marked BTC exposure ≤1%. A near-constant episode has "
              "hourly exposure standard deviation ≤2 percentage points. Exact cash time uses a tolerance of 1e-8.",
              "", "| Configuration | Near-cash final episodes | Near-constant final episodes | Closest preset fixed allocation | Its mean return |",
              "|---|---:|---:|---|---:|"]
    for name, group in configs.items():
        episodes = [episode for run in group["runs"].values()
                    for episode in run["models"]["final"]["lengths"]["720"]["episodes"]]
        exposure = group["seed_stats"]["final"]["720"]["avg_btc_exposure"]["mean"]
        target = min((25, 50, 75), key=lambda value: abs(exposure - value / 100))
        benchmark = references["traditional"]["720"][f"Fixed {target}% BTC"]["mean"]["return"]
        lines.append(f"| {name} | {int(sum(row['near_cash'] for row in episodes))}/{len(episodes)} | "
                     f"{int(sum(row['near_constant_exposure'] for row in episodes))}/{len(episodes)} | "
                     f"{target}% BTC | {benchmark:+.2%} |")
    flagged = []
    for name, group in configs.items():
        for seed, run in group["runs"].items():
            for label in ("final", "best"):
                episodes = run["models"][label]["lengths"]["720"]["episodes"]
                cash = [str(i + 1) for i, row in enumerate(episodes) if row["near_cash"]]
                constant = [str(i + 1) for i, row in enumerate(episodes) if row["near_constant_exposure"]]
                if cash or constant:
                    flagged.append(f"- {name}, seed {seed}, {label} — near cash in {', '.join(cash) or 'none'}; "
                                   f"near constant in {', '.join(constant) or 'none'}.")
    lines += ["", "Flags by policy and primary episode number", ""]
    lines += flagged or ["No policies triggered either flag in the primary episodes."]
    lines += ["", "The closest preset comparison is descriptive and was chosen after measuring exposure. "
              "Sparse preset levels can leave large exposure mismatches, particularly near cash.", "",
              "## Reward magnitude and optimization", "",
              "| Configuration | Mean absolute base reward | Mean turnover penalty | Mean drawdown penalty | Mean positive steps outweighed | Shaped p05 / p50 / p95 |",
              "|---|---:|---:|---:|---:|---|"]
    for name, group in configs.items():
        runs = [run["reward_diagnostics"] for run in group["runs"].values()]
        m = lambda key: float(np.mean([row[key] for row in runs]))
        positive = sum(row["positive_reward_steps"] for row in runs)
        share = sum((row["penalties_exceed_positive_reward_share"] or 0) * row["positive_reward_steps"]
                    for row in runs) / positive if positive else None
        quantiles = [float(np.mean([row["shaped_reward_quantiles"][q] for row in runs])) for q in ("0.05", "0.5", "0.95")]
        share_text = f"{share:.2%}" if share is not None else "undefined"
        lines.append(f"| {name} | {m('mean_abs_base_return_reward'):.5f} | {m('mean_turnover_penalty'):.5f} | "
                     f"{m('mean_drawdown_penalty'):.5f} | {share_text} | "
                     + " / ".join(f"{value:+.4f}" for value in quantiles) + " |")
    lines += ["", "Quantiles are means of the per-seed quantiles. The outweighed fraction is pooled over "
              "steps with positive base reward. A high value signals reward dominance on favorable steps, "
              "and aggregate mean penalties reveal whether that extends across the whole run.", "",
              "| Configuration | Final actor loss (mean) | Final critic loss (mean) | Highest rollout KL | Highest clip fraction | Final explained variance (mean) |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, group in configs.items():
        logs = [run["reward_diagnostics"] for run in group["runs"].values()]
        m = lambda key: np.mean([row["optimizer_last"][key] for row in logs])
        peak = lambda key: max(row["optimizer"][key]["max"] for row in logs)
        lines.append(f"| {name} | {m('policy_gradient_loss'):+.4f} | {m('value_loss'):.4f} | "
                     f"{peak('approx_kl'):.4f} | {peak('clip_fraction'):.3f} | {m('explained_variance'):+.3f} |")
    lines += ["", "Training checked finite observations, rewards, losses, and policy parameters. These "
              "diagnostics describe optimization behavior and do not establish convergence.", "",
              "## Frozen-policy transaction cost sensitivity", "",
              "| Configuration | Zero cost | Standard cost | Double cost |",
              "|---|---:|---:|---:|"]
    sensitivity = {"V1 matched": references["v1_matched_sensitivity"], **{
        f"V2 {key} pp": group["sensitivity_seed_stats"]["final"] for key, group in references["v2"].items()
    }, **{name: group["sensitivity_stats"]["final"] for name, group in configs.items()}}
    for name, row in sensitivity.items():
        lines.append(f"| {name} | " + " | ".join(f"{row[cost]['return']['mean']:+.2%}" for cost in ("0", "1", "2")) + " |")
    lines += ["", "Costs can change subsequent portfolio observations and therefore policy actions. No "
              "policy is retrained in these sensitivity tests.", "",
              "## Primary benchmark comparisons", "",
              "| Strategy | Mean actual net return | Max drawdown | Costs | Average BTC exposure |",
              "|---|---:|---:|---:|---:|"]
    compare = {name: value["mean"] for name, value in references["traditional"]["720"].items()}
    compare["V1 selected"] = references["v1_selected"]["lengths"]["720"]["mean"]
    compare["V2 selected"] = references["v2_selected_metrics"]["lengths"]["720"]["mean"]
    compare["V3 selected"] = selected
    for threshold, values in references["v2"].items():
        random = values["random_target_seed_stats"]["720"]
        compare[f"Random target {threshold} pp"] = {
            key: random[key]["mean"] for key in ("return", "max_drawdown", "total_cost", "avg_btc_exposure")
        }
    for name, row in compare.items():
        lines.append(f"| {name} | {row['return']:+.2%} | {row['max_drawdown']:.2%} | "
                     f"${row['total_cost']:.2f} | {row['avg_btc_exposure']:.2%} |")
    lines += ["", "Financial metrics retain the Phase 5 definitions, including 8,760 hours per year and "
              "null for undefined risk ratios. Per-episode breakdowns, selected and fixed-budget seed dispersion, "
              "target distributions, skipped rebalances, and 360-/1,440-hour results are in "
              "[experiment_summary.json](experiment_summary.json). The reserved test set was never used. "
              "Validation selection, shared periods, and only three seeds limit the strength of the conclusions.", ""]
    return "\n".join(lines)


def reward_component_chart(output, configurations):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, key in zip(axes.flat, REWARD_FIELDS):
        for name, group in configurations.items():
            summaries = [run["reward_diagnostics"] for run in group["runs"].values()]
            bins = [row["reward_component_histograms"][key] for row in summaries]
            y = np.sum([row["counts"] for row in bins], axis=0) / sum(row["steps"] for row in summaries)
            ax.stairs(y, bins[0]["edges"], label=name)
        ax.set(title=key.replace("_", " ").capitalize(), ylabel="Share per bin", xlabel="Reward units")
        ax.set_yscale("log")
        ax.grid(alpha=.22)
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle("Historical simulation | Training reward component distributions")
    fig.savefig(output / "reward_distributions.png", dpi=140)
    plt.close(fig)


def charts(output, result, comparison, training_traces):
    configurations = result["configurations"]
    refs = result["comparisons"]
    final = {name: row["seed_stats"]["final"]["720"] for name, row in configurations.items()}

    def save(file, title, ylabel, draw, xlabel=""):
        fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
        draw(ax)
        ax.set(title=f"Historical simulation | {title}", ylabel=ylabel, xlabel=xlabel)
        ax.grid(alpha=.22)
        fig.savefig(output / f"{file}.png", dpi=140)
        plt.close(fig)

    def bars(ax, key, scale=1, error=False, table=final):
        names = list(table)
        ax.bar(names, [row[key]["mean"] * scale for row in table.values()], color="C0",
               yerr=[row[key]["std"] * scale for row in table.values()] if error else None,
               capsize=4 if error else 0)
        if len(names) > 8:
            ax.tick_params(axis="x", rotation=25)

    for file, title, unit, key, scale, error in (
        ("validation_returns", "Fixed-budget net return by reward", "Return (%)", "return", 100, False),
        ("seed_variability", "Net return and sample seed SD", "Return (%)", "return", 100, True),
        ("max_drawdown", "Mean maximum validation drawdown", "%", "max_drawdown", 100, False),
        ("btc_exposure", "Mean close-marked BTC exposure", "%", "avg_btc_exposure", 100, False),
        ("average_fill_notional", "Mean executed fill notional", "USD", "average_transaction_notional", 1, False),
    ):
        save(file, title, unit, lambda ax, k=key, s=scale, e=error: bars(ax, k, s, e))

    versions = {
        "V1": refs["v1_matched_stats"]["720"],
        **{f"V2 {key} pp": group["seed_stats"]["final"]["720"] for key, group in refs["v2"].items()},
        **{f"V3 {key}": value for key, value in final.items()},
    }
    save("version_comparison", "V1 vs V2 vs V3 at matched budget", "Net return (%)",
         lambda ax: bars(ax, "return", 100, False, versions))

    def turnover(ax):
        for name, row in final.items():
            ax.scatter(row["turnover"]["mean"], row["return"]["mean"] * 100, label=name)
        ax.legend(ncol=2)

    save("turnover_and_return", "Turnover versus mean net return", "Net return (%)", turnover, "Turnover (× equity)")

    def coefficient(ax):
        names = ("Control", "T1", "T2", "T3")
        ax.plot([CONFIGURATIONS[name][1] for name in names],
                [final[name]["total_cost"]["mean"] for name in names], marker="o")

    save("cost_by_penalty", "V2 action space costs vs turnover coefficient", "Mean modeled costs (USD)",
         coefficient, "Turnover coefficient")

    reward_component_chart(output, configurations)

    def rewards(ax):
        selected = result["winner"]
        frame = training_traces[selected["config"], selected["seed"]]
        ax.plot(frame.episode, frame.shaped_reward, label="Summed shaped reward")
        ax.plot(frame.episode, 100 * (frame.final_equity / 10_000 - 1), label="Actual net return (%)")
        ax.legend()

    save("reward_vs_equity_return", "Selected run training rewards and actual returns", "Episode result",
         rewards, "Training episode")

    def equity(ax):
        for i, episode in enumerate(comparison):
            for j, (label, (initial, steps)) in enumerate(episode.items()):
                rows = [initial, *steps]
                ax.plot([row["timestamp"] for row in rows], [row["portfolio_value"] for row in rows],
                        color=f"C{j % 10}", linestyle="--" if j >= 10 else "-",
                        label=label if i == 0 else None)
        ax.legend(ncol=3, fontsize=8)

    save("benchmark_equity", "Selected V3 versus traditional benchmarks", "Equity (USD)", equity, "UTC")

    def sensitivity(ax):
        groups = {"V1": refs["v1_matched_sensitivity"], "V2 10 pp": refs["v2"]["10"]["sensitivity_seed_stats"]["final"],
                  **{name: group["sensitivity_stats"]["final"] for name, group in configurations.items()}}
        for name, stats in groups.items():
            ax.plot(("Zero", "Standard", "Double"), [100 * stats[cost]["return"]["mean"] for cost in ("0", "1", "2")],
                    marker="o", label=name)
        ax.legend(ncol=3, fontsize=8)

    save("transaction_cost_sensitivity", "Frozen-policy execution cost sensitivity", "Net return (%)", sensitivity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--v2-root", type=Path, default=V2_ROOT)
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    parser.add_argument("--wait", action="store_true", help="Evaluate as each training run finishes")
    args = parser.parse_args()
    result, comparison, training_traces = replay(args.root, args.v2_root, args.splits, wait=args.wait)
    path = args.root / "analysis"
    path.mkdir(parents=True, exist_ok=True)
    (path / "experiment_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (path / "research_report.md").write_text(research_report(result))
    charts(path, result, comparison, training_traces)
    print(json.dumps(result["winner"], indent=2))


if __name__ == "__main__":
    main()

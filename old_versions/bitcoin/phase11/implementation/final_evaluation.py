"""Explicitly authorized replay of the registered reserved partition."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, _load_partition
from old_versions.bitcoin.V6.evaluate_ppo_v6 import write_trace
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.phase5_validation import advanced_metrics, target_episode
from old_versions.bitcoin.shared.phase8_metrics import allocation_benchmark, metrics, policy_episode
from old_versions.bitcoin.phase11.implementation.protocol import ENVIRONMENT, ROOT, SEAL, SEEDS, config, digest, read, validate
from old_versions.bitcoin.shared.recurrent_inference import RecurrentInference
from old_versions.bitcoin.V1.trading_env_v1 import CryptoTradingEnvV1
from old_versions.bitcoin.V4.trading_env_v4 import CryptoTradingEnvV4
from old_versions.bitcoin.V1.train_ppo import _write_json, algorithm_class


def check_model(root, entry, protocol):
    for field in ("checkpoint", "normalizer", "metadata"):
        if digest(root / entry[field]) != entry[f"{field}_sha256"]:
            raise ValueError(f"Frozen {field} digest differs for {entry['role']} seed {entry['seed']}")
    meta = read(root / entry["metadata"])
    spec = config(entry["role"], entry["seed"])
    configuration = asdict(spec)
    if spec.recurrent_hidden is None:
        configuration.pop("recurrent_hidden")
    if (not meta.get("final_only") or meta["configuration"] != configuration
            or meta["combined_training_rows"] != protocol["final_training_rows"]
            or meta["normalization_sha256"] != entry["normalizer_sha256"]
            or any(meta["dataset"][name] != protocol["partitions"][name] for name in ("train", "validation"))
            or any(meta["environment"][key] != value for key, value in protocol["environment"].items())):
        raise ValueError("Final training metadata differs from the frozen protocol")
    proc = FeatureProcessor.load(root / entry["normalizer"])
    fit = proc._fitted_parameters()
    if (fit["first_fit_available_at"] <= protocol["training_start_utc"]
            or fit["last_fit_available_at"] > protocol["training_end_exclusive_utc"]):
        raise ValueError("Normalizer outside final training period")
    model = algorithm_class(spec).load(root / entry["checkpoint"], device="cpu")
    if (list(model.observation_space.shape) != protocol["observation_shape"]
            or model.action_space.n != 3 or model.action_space.start != 0
            or model.observation_space.dtype != np.float32
            or model.observation_space.high[-1] != 2
            or model.num_timesteps != 8448 or model.gamma != spec.gamma or model.gae_lambda != spec.gae_lambda
            or model.policy_kwargs["net_arch"] != {"pi": spec.actor_layers, "vf": spec.critic_layers}
            or model.policy_kwargs["activation_fn"] is not torch.nn.Tanh
            or (spec.recurrent_hidden is not None and model.policy.lstm_actor.hidden_size != spec.recurrent_hidden)
            or model.reward_experiment_signature["environment"] != meta["environment"]):
        raise ValueError("Checkpoint does not implement the frozen model configuration")
    return model, proc


def evaluate(candles, candidates, output, protocol):
    torch.set_num_threads(1)
    hour_limit = protocol["episode_market_hours"]
    portfolio_settings = {key: ENVIRONMENT[key] for key in ("initial_cash", "fee", "slippage", "transaction_fraction")}
    selected = candidates[0][2]
    try:
        hourly = CryptoTradingEnvV1(candles, selected, mode="validation", episode_steps=hour_limit, **portfolio_settings)
    except ValueError as error:
        if "No contiguous warmed segment" not in str(error):
            raise
        return {"status": "insufficient coverage", "complete_episodes": 0, "score": None}
    settings = {**ENVIRONMENT, "episode_steps": hour_limit}
    starts = hourly.evaluation_starts()
    trend = candles.set_index("timestamp")["close"].pct_change(24)
    trend.index += pd.Timedelta(hours=1)
    models, benchmarks, chart = [], [], []
    with gzip.open(output / "hourly_replays.jsonl.gz", "wt", encoding="utf-8") as stream:
        random_env = CryptoTradingEnvV4(candles, selected, mode="validation", **settings)
        for index, start in enumerate(starts):
            holds = {
                "cash": target_episode(hourly, start, lambda *_: None),
                "buy_hold": target_episode(hourly, start, lambda _, h: 1. if h == 0 else None),
                **{f"fixed{k}": allocation_benchmark(hourly, start, 12, k / 100) for k in (25, 50, 75)},
                "trend12": target_episode(hourly, start, lambda row, h:
                                          float(trend.loc[row["timestamp"]] > 0) if h % 12 == 0 else None),
            }
            item = {name: advanced_metrics(*trace) for name, trace in holds.items()}
            for name, trace in holds.items():
                write_trace(stream, name, index, *trace, None)
            item["random12"] = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed + index)
                trace = policy_episode(random_env, None, start, choose=lambda *_: rng.integers(3))
                item["random12"].append(metrics(*trace))
                write_trace(stream, f"random12-{seed}", index, *trace)
            benchmarks.append(item)
            chart.append({name: [trace[0], *trace[1]] for name, trace in holds.items()})
        for entry, policy, proc in candidates:
            role, seed = entry["role"], entry["seed"]
            results = {}
            for cost in protocol["cost_multipliers"]:
                env = CryptoTradingEnvV4(candles, proc, mode="validation", **{
                    **settings, "fee": settings["fee"] * cost, "slippage": settings["slippage"] * cost})
                if not set(starts) <= set(env._times[env._starts]):
                    raise ValueError("Candidate episode coverage differs")
                results[str(cost)] = []
                for index, start in enumerate(starts):
                    choose = RecurrentInference(policy).choose if role == "R2" else None
                    trace = policy_episode(env, policy, start, choose=choose)
                    item = metrics(*trace)
                    write_trace(stream, f"{role}-{seed}-cost{cost}", index, *trace)
                    if cost == 1:
                        chart[index][f"{role}-{seed}"] = [trace[0], *trace[1]]
                        matched = allocation_benchmark(hourly, start, 12, item["avg_btc_exposure"])
                        item["exposure_match"] = advanced_metrics(*matched)
                        write_trace(stream, f"{role}-{seed}-exposure-match", index, *matched, None)
                    results[str(cost)].append(item)
            models.append({"role": role, "seed": seed, "costs": results})
    primary = [run for run in models if run["role"] == protocol["primary_role"]]
    standard = [ep for run in primary for ep in run["costs"]["1"]]
    mean = lambda seq: float(np.mean(list(seq)))
    net = mean(ep["return"] for ep in standard)
    comparisons = {name: mean(row[name]["return"] for row in benchmarks)
                   for name in ("cash", "buy_hold", "fixed25", "fixed50", "fixed75", "trend12")}
    comparisons["random12"] = mean(row["return"] for ep in benchmarks for row in ep["random12"])
    comparisons["exposure_match"] = mean(row["exposure_match"]["return"] for row in standard)
    sensitivity = {str(cost): mean(ep["return"] for run in primary for ep in run["costs"][str(cost)])
                   for cost in protocol["cost_multipliers"]}
    risk = {field: mean(row[field] for row in standard) if all(row[field] is not None for row in standard) else None
            for field in ("sharpe", "sortino")}
    worst_dd = max(row["max_drawdown"] for row in standard)
    seed_means = {str(run["seed"]): mean(row["return"] for row in run["costs"]["1"]) for run in primary}
    criteria = {
        "positive_return_and_cash": net > 0,
        "buy_hold": net > comparisons["buy_hold"],
        "fixed": all(net > comparisons[key] for key in ("fixed25", "fixed50", "fixed75")),
        "random": net > comparisons["random12"], "trend": net > comparisons["trend12"],
        "exposure_match": net > comparisons["exposure_match"],
        "risk_adjusted": all(value is not None and value > 0 for value in risk.values()),
        "drawdown": worst_dd <= .20, "seeds": sum(value > 0 for value in seed_means.values()) >= 2,
        "cost_sensitivity": sensitivity["0"] > 0 and sensitivity["2"] >= 0,
    }
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    for index, cohort in enumerate(chart):
        for name, rows in cohort.items():
            times = [row["timestamp"] for row in rows]
            for axis, field in zip(axes, ("portfolio_value", "drawdown")):
                axis.plot(times, [row[field] for row in rows], label=name if index == 0 else None)
    axes[0].set(title="Held-out historical simulation", ylabel="Equity (USD)")
    axes[1].set(ylabel="Drawdown fraction")
    axes[0].legend(ncol=4, fontsize=8)
    fig.savefig(output / "equity_and_drawdown.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    axes[0].bar(["V4", *comparisons], [100 * x for x in [net, *comparisons.values()]])
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].set(title="Registered benchmark comparisons", ylabel="Mean net return (%)")
    axes[1].plot(("Zero", "Standard", "Double"), [100 * sensitivity[str(n)] for n in (0, 1, 2)], marker="o")
    axes[1].set(title="Frozen V4 cost scenarios", ylabel="Mean net return (%)")
    fig.savefig(output / "benchmarks_and_costs.png", dpi=140)
    plt.close(fig)
    enough = len(starts) >= protocol["minimum_primary_episodes_for_success"]
    return {"status": ("criteria met" if all(criteria.values()) else "criteria unmet") if enough else "insufficient coverage",
            "complete_episodes": len(starts), "score": net, "criteria": criteria,
            "individual_comparison_passes": {name: net > value for name, value in comparisons.items()},
            "benchmarks": benchmarks, "benchmark_means": comparisons, "models": models,
            "sensitivity": sensitivity, "risk": risk, "seed_means": seed_means, "worst_drawdown": worst_dd}


def authorized_run(root, splits, authorized):
    if not authorized:
        raise PermissionError("Explicit --authorize-reserved-test is required")
    seal = root / SEAL
    if digest(seal) != (root / "protocol.sha256").read_text().strip():
        raise ValueError("Evaluation protocol digest differs")
    protocol = read(seal)
    validate(protocol)
    manifest_path = splits / "manifest.json"
    if digest(manifest_path) != protocol["manifest_sha256"]:
        raise ValueError("Dataset manifest differs")
    manifest = read(manifest_path)
    if manifest["partitions"] != protocol["partitions"]:
        raise ValueError("Dataset partitions differ")
    torch.set_num_threads(1)
    candidates = [(entry, *check_model(root, entry, protocol)) for entry in protocol["models"]]
    output = root / "heldout-results"
    output.mkdir(exist_ok=False)
    record = {"authorized_access_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": digest(seal), "partition": protocol["partitions"]["test"]["file"],
              "expected_sha256": protocol["partitions"]["test"]["sha256"]}
    with (root / "first_reserved_test_access.json").open("x", encoding="utf-8") as stream:
        print(json.dumps(record, indent=2), file=stream)
    # This is the sole reserved market-data access, after all gates and the audit write.
    candles = _load_partition(splits, manifest, "test")
    result = evaluate(candles, candidates, output, protocol)
    result["access"] = record
    _write_json(output / "results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    parser.add_argument("--authorize-reserved-test", action="store_true")
    args = parser.parse_args()
    if not args.authorize_reserved_test:
        parser.error("Reserved test is sealed. Explicit --authorize-reserved-test is required.")
    print(authorized_run(args.root, args.splits, args.authorize_reserved_test)["status"])


if __name__ == "__main__":
    main()

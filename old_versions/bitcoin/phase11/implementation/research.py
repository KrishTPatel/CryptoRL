"""Consolidate previously recorded research without opening any market files."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from old_versions.bitcoin.phase11.implementation.protocol import ROOT, read
from old_versions.bitcoin.V4.run_ppo_v4 import Spec
from old_versions.bitcoin.V1.train_ppo import _write_json


SOURCES = {
    "V1": "ppo_v1/phase5", "V2": "ppo_v2/phase6", "V3": "ppo_v3/phase7",
    "V4": "ppo_v4/phase8", "V5": "ppo_v5/phase9", "V6": "ppo_v6/phase10",
}
METRICS = ("return", "max_drawdown", "sharpe", "sortino", "turnover", "total_cost",
           "avg_btc_exposure", "fees", "slippage", "final_value")


def mean(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def row(version, name, partition, seed, label, step, directory, episodes, zero=(), matched=()):
    meta = read(directory / "metadata.json")
    cfg = meta["configuration"]
    environment = meta["environment"]
    return {
        "version": version, "configuration": name, "partition": partition, "seed": seed,
        "checkpoint": label, "decisions": step,
        "simulated_market_hours": step * environment.get("decision_hours", 1),
        "training_budget_decisions": cfg["total_timesteps"],
        "architecture": meta.get("architecture", {"policy": cfg["policy"], "actor": cfg["actor_layers"],
                                                  "critic": cfg["critic_layers"], "activation": cfg["activation"]}),
        "observation_dimensions": meta["observation_shape"][0], "parameters": meta["parameter_count"],
        "actions": meta["actions"], "reward": meta.get("reward_configuration", {
            "lambda_turnover": 0, "lambda_drawdown": 0,
        }),
        "decision_hours": environment.get("decision_hours", 1), "training_coverage": meta["dataset"]["train"],
        "training_seconds_full_run": read(directory / "training_summary.json")["duration_seconds"],
        "evaluation_periods": [{"start": item["start_utc"], "end": item["end_utc"]} for item in episodes],
        **{key: mean(episodes, key) for key in METRICS},
        "zero_cost_return": mean(zero, "return"), "exposure_matched_return": mean(matched, "return"),
        "run_directory": directory.as_posix(),
    }


def collect(models=Path("models")):
    output = []
    for version, relative in SOURCES.items():
        root = models / relative
        data = read(root / "analysis/experiment_summary.json")
        if version == "V1":
            for seed, run in data["runs"].items():
                for step, record in run["checkpoints"].items():
                    stages = record["lengths"]["720"]
                    tag = ("final" if int(step) == run["training"]["actual_timesteps"] else
                           "scheduled best" if int(step) == run["training"]["best_step"] else "checkpoint")
                    if int(step) == run["milestones"]["100000"]:
                        tag += " / matched 100k"
                    output.append(row(version, "V1", "original", int(seed), tag, int(step), root / f"seed-{seed}",
                                      stages["episodes"], record["cost_sensitivity"].get("0", {}).get("episodes", [])))
        elif version in ("V2", "V3"):
            groups = data["v2"] if version == "V2" else data["configurations"]
            for name, group in groups.items():
                for seed, run in group["runs"].items():
                    directory = root / (f"threshold-{int(name):02d}-seed-{seed}" if version == "V2"
                                        else f"{name}-seed-{seed}")
                    for tag, model in run["models"].items():
                        output.append(row(version, name, "original", int(seed), tag,
                                          model.get("timesteps", model.get("steps")), directory,
                                          model["lengths"]["720"]["episodes"], model["sensitivity"]["0"]["episodes"]))
        else:
            for run in data["runs"]:
                version_name = (Spec(**run["spec"]).key if version == "V4" else
                                run.get("configuration", run.get("architecture")))
                partition, seed = run["partition"], run["seed"]
                directory = root / partition / version_name / f"seed-{seed}"
                for tag in ("final", "best"):
                    step = run["training"]["actual_timesteps" if tag == "final" else "best_step"]
                    zero = run.get("cost_sensitivity", {}).get("0", []) if tag == "final" else []
                    matches = []
                    if tag == "final":
                        comps = run.get("comparators", run.get("diagnostic_benchmarks", []))
                        matches = [item.get("exposure_matched", item.get("exposure_matched_retrospective"))
                                   for item in comps]
                        matches = [item for item in matches if item is not None]
                    output.append(row(version, version_name, partition, seed, tag, step, directory,
                                      run[tag]["episodes"], zero, matches))
        for path in sorted(root.glob("smoke*/**/training_summary.json")):
            directory = path.parent
            summary = read(path)
            meta = read(directory / "metadata.json")
            if (directory / "validation.jsonl").exists():
                logged = {item["timesteps"]: item["per_episode"]
                          for line in (directory / "validation.jsonl").read_text().splitlines()
                          if (item := json.loads(line)).get("per_episode")}
                for tag, step in (("final", summary["actual_timesteps"]),
                                  ("scheduled best", summary["best_step"])):
                    if step in logged:
                        output.append(row(version, directory.relative_to(root).as_posix(), "smoke", meta["configuration"]["seed"],
                                          tag, step, directory, logged[step]))
    smoke = models / "ppo_v1/smoke-10000-seed42"
    summary = read(smoke / "training_summary.json")
    recorded = read(smoke / "evaluation/best/metrics.json")
    episodes = [item["PPO"] for item in recorded["episodes"]]
    output.append(row("V1", "Smoke", "original-1440h", 42, "scheduled best", summary["best_step"], smoke, episodes))
    return output


def grouped(rows):
    groups = defaultdict(list)
    for item in rows:
        scope = "development" if item["partition"].startswith("fold-") else item["partition"]
        tag = item["checkpoint"]
        if tag.endswith(" / matched 100k"):
            groups[item["version"], item["configuration"], scope, "matched 100k"].append(item)
            tag = tag.split(" / ")[0]
        if tag == "checkpoint":
            continue
        groups[item["version"], item["configuration"], scope, tag].append(item)
    return [{
        "version": keys[0], "configuration": keys[1], "scope": keys[2], "checkpoint": keys[3],
        "cells": len(items), "seeds": sorted({item["seed"] for item in items}),
        **{field: mean(items, field) for field in (*METRICS, "zero_cost_return", "exposure_matched_return")},
    } for keys, items in groups.items()]


def consolidate(output=ROOT, models=Path("models")):
    rows = collect(models)
    aggregates = grouped(rows)
    run_counts = {version: len({r["run_directory"] for r in rows if r["version"] == version})
                  for version in SOURCES}
    references = {
        "V1": ("V1", "original", "matched 100k"),
        "V2": ("10", "original", "final"), "V3": ("V1-T2", "original", "final"),
        "V4": ("t1-h12-g0.999-e0.01", "original", "final"),
        "V5": ("MT3", "original", "final"), "V6": ("R2", "original", "final"),
    }
    progression = {}
    for version, (name, scope, label) in references.items():
        record = next(item for item in aggregates if item["version"] == version and item["configuration"] == name
                      and item["scope"] == scope and label in item["checkpoint"])
        progression[version] = {"original_return": record["return"], "configuration": name,
                                "runs": run_counts[version], "checkpoint": record["checkpoint"]}
    out = {"source_paths": {version: (models / relative / "analysis/experiment_summary.json").as_posix()
                            for version, relative in SOURCES.items()},
           "runs": rows, "seed_averages": aggregates, "progression": progression,
           "run_count_definition": "Distinct indexed training directories, including smoke runs where episode metrics were recorded."}
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "consolidated_research.json", out)
    lines = ["# CryptoRL V1–V6 consolidated research", "",
             "Historical simulations on research partitions. Comparable portfolios use the registered evaluation "
             "windows. Budget, feature coverage, execution cadence, and selection scope still differ by experiment.", "",
             "| Version | Original comparison | Net return | Indexed training runs |", "|---|---|---:|---:|"]
    for version, item in progression.items():
        lines.append(f"| {version} | {item['configuration']} | {item['original_return']:+.2%} | {item['runs']} |")
    lines += ["", "The JSON records architecture, dimensions, parameters, actions, reward coefficients, "
              "clock, training bounds, episode dates, risk, turnover, cost, exposure, and any saved cost or "
              "exposure-match comparison for each indexed checkpoint. Null means the source did not supply "
              "that measurement at the consolidated 720-hour horizon. The original smoke comparison is 1,440 hours.",
              "", "## Final candidate", "", "V4 is primary. It was simpler and had more consistent secondary "
              "performance than R2. R2 is a secondary comparator only. V4's historical validation mean was "
              "negative, and the extra fold and development folds do not establish reliable profitability.",
              "", "Six fresh, fixed-budget models train on all permitted pre-test rows. The historical models "
              "and their evaluation results remain separate. Their final training combines the old train and "
              "validation partitions, freezing a new normalizer fitted only on that combined history. No seed "
              "or interim checkpoint is selected on the reserved partition.", "",
              "See [integrity audit](../../phase11/integrity_audit.md), [frozen protocol](evaluation_protocol.json), "
              "and [consolidated metrics](consolidated_research.json).", ""]
    (output / "research_report.md").write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    consolidate(args.root)

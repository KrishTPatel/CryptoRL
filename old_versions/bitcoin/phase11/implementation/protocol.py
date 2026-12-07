"""Canonical Phase 11 rules. This module never loads a dataset."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from old_versions.bitcoin.V4.run_ppo_v4 import Spec, config_for
from old_versions.bitcoin.V6.run_ppo_v6 import configuration


ROOT = Path("models/phase11")
SEEDS = (42, 123, 456)
ROLES = ("V4", "R2")
SEAL = "evaluation_protocol.json"
BENCHMARKS = ("cash", "buy_hold", "fixed25", "fixed50", "fixed75", "random12", "trend12", "exposure_match")
ENVIRONMENT = {"initial_cash": 10_000., "fee": .001, "slippage": .0005, "transaction_fraction": .25,
               "decision_hours": 12, "hourly_gamma": .999,
               "reward_config": {"lambda_turnover": 1., "lambda_drawdown": 0.}}


def config(role, seed):
    if role not in ROLES or seed not in SEEDS:
        raise ValueError("Unregistered role or seed")
    return (config_for(Spec(1., 12, .999, .01), seed, hours=101376) if role == "V4"
            else configuration("R2", seed))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rules():
    return {
        "version": 1, "phase": "Phase 12 reserved evaluation",
        "primary_role": "V4", "secondary_role": "R2", "seeds": list(SEEDS),
        "training_configs": {role: {str(seed): asdict(config(role, seed)) for seed in SEEDS} for role in ROLES},
        "environment": ENVIRONMENT, "training_target_market_hours": 101376, "observation_shape": [269],
        "action_labels": ["Hold", "Buy", "Sell"], "cost_multipliers": [0, 1, 2],
        "episode_market_hours": 720, "minimum_primary_episodes_for_success": 2,
        "episode_rule": "Use only the verified holdout partition, warm from its own past, and call V4 evaluation_starts: earliest eligible 720-hour episode per available run, continuing greedily with 197 hours of warm-up separation. Skip incomplete episodes; never bridge a gap. If zero qualify, record insufficient coverage and no score.",
        "warmup": "Frozen hourly normalizer and 197 consecutive hourly candles before first decision. No pre-test warm-up and no imputation.",
        "benchmarks": {
            "cash": "Hold cash throughout",
            "buy_hold": "One full-exposure buy at first eligible next open, then hold",
            **{f"fixed{k}": f"Target {k}% BTC first, then check every 24h and rebalance if close-marked allocation differs by at least five percentage points"
               for k in (25, 50, 75)},
            "random12": "Uniform Buy/Sell/Hold every 12h; average seeds 42, 123, 456, RNG seed offset by chronological episode index",
            "trend12": "Every 12h target 100% BTC if trailing 24h BTC return is positive, otherwise cash; completed closes only",
            "exposure_match": "Retrospective fixed allocation equal to each policy episode's average marked exposure, same daily five-point rebalancing; diagnostic only",
        },
        "primary_metric": "Standard-cost V4 mean net episode return, equal weight across seeds and within seed across complete episodes. Use final checkpoints only.",
        "risk_metrics": "Hourly marked equity: annualized volatility, Sharpe and Sortino at 8,760 hours, max drawdown, turnover, fees, slippage, average exposure, fills and tail behavior. Undefined ratios remain null.",
        "success": {
            "positive_return_and_cash": "Primary mean > 0",
            "buy_hold": "Primary mean > buy-and-hold mean",
            "fixed": "Primary mean > every fixed BTC allocation mean",
            "random": "Primary mean > seed-averaged same-clock random mean",
            "trend": "Primary mean > same-clock trend mean",
            "exposure_match": "Primary mean > paired retrospective exposure-matched mean",
            "risk_adjusted": "Mean defined Sharpe and Sortino > 0, with a defined score for every episode",
            "drawdown": "Worst individual seed/episode drawdown ≤20%",
            "seeds": "At least two seed means > 0",
            "cost_sensitivity": "Zero-cost mean > 0 and double-cost mean ≥0",
            "overall": "Research success requires all conditions plus at least two complete episodes. Otherwise unmet or insufficient coverage. No profitability or trading-readiness claim follows from a pass.",
        },
    }


def validate(protocol):
    fixed = rules()
    if any(protocol.get(key) != value for key, value in fixed.items()):
        raise ValueError("Frozen protocol rules differ")
    entries = protocol["models"]
    if [(m["role"], m["seed"]) for m in entries] != [(role, seed) for role in ROLES for seed in SEEDS]:
        raise ValueError("Expected all registered independent seed checkpoints")
    for role in ROLES:
        group = [m for m in entries if m["role"] == role]
        for m in group:
            expected = Path("final") / role / f"seed-{m['seed']}"
            for name, file in (("checkpoint", "final.zip"), ("normalizer", "feature-normalization.json"),
                               ("metadata", "metadata.json")):
                if Path(m[name]) != expected / file or len(m[f"{name}_sha256"]) != 64:
                    raise ValueError("Invalid frozen artifact identifier")
    specs = protocol["partitions"]
    if (set(specs) != {"train", "validation", "test"}
            or specs["test"]["file"] != "test.csv"
            or specs["train"]["end_utc_exclusive"] != specs["validation"]["start_utc_inclusive"]
            or specs["validation"]["end_utc_exclusive"] != specs["test"]["start_utc_inclusive"]
            or protocol["final_training_rows"] != specs["train"]["rows"] + specs["validation"]["rows"]):
        raise ValueError("Unregistered train/validation/holdout boundaries")

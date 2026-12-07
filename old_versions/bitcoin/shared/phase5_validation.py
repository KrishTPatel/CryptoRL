"""Coverage, benchmarks and performance metrics for Phase 5 validation."""

import itertools

import numpy as np
import pandas as pd

from old_versions.bitcoin.V1.evaluate_ppo import episode_metrics, run_episode
from old_versions.bitcoin.shared.historical_data import HOUR
from old_versions.bitcoin.shared.random_agent import run_random_episode
from old_versions.bitcoin.V1.trading_env_v1 import BUY, HOLD, CryptoTradingEnvV1


LENGTHS = (360, 720, 1440)
PRIMARY = 720
RANDOM_SEEDS = (42, 123, 456)
ANNUAL_HOURS = 365 * 24


def coverage(candles, processor, environments):
    times = pd.DatetimeIndex(candles["timestamp"])
    spans = np.split(np.arange(len(times)), np.flatnonzero(times[1:] - times[:-1] != HOUR) + 1)
    available, _ = processor.observations(candles)
    features = processor.indicators(candles)
    segments = []
    for span in spans:
        first, last = times[span[0]], times[span[-1]]
        index = (available > first) & (available <= last + HOUR)
        feature_count = int(((features.index > first) & (features.index <= last + HOUR)).sum())
        segments.append({
            "start_utc": first.isoformat(), "end_utc_exclusive": (last + HOUR).isoformat(),
            "hours": len(span), "feature_rows": feature_count, "observation_windows": int(index.sum()),
            "indicator_warmup_or_invalid_rows": len(span) - feature_count,
            "additional_lookback_rows": feature_count - int(index.sum()),
        })
    missing = pd.date_range(times[0], times[-1], freq="h").difference(times)
    periods = [(length, start, start + length * HOUR) for length, env in environments.items()
               for start in env.evaluation_starts()]
    overlap = []
    for (length_a, start_a, end_a), (length_b, start_b, end_b) in itertools.combinations(periods, 2):
        overlap_hours = max(0, int((min(end_a, end_b) - max(start_a, start_b)) // HOUR))
        if overlap_hours:
            overlap.append({"length_a": length_a, "start_a": start_a.isoformat(),
                            "length_b": length_b, "start_b": start_b.isoformat(), "hours": overlap_hours})
    return {
        "start_utc": times[0].isoformat(), "end_utc_exclusive": (times[-1] + HOUR).isoformat(),
        "observed_candles": len(times), "observation_windows": len(available),
        "minimum_warmup_and_lookback_candles": processor.required_candles,
        "missing_candles_utc": [stamp.isoformat() for stamp in missing],
        "segments": segments,
        "episodes": {str(length): [{"start": start.isoformat(), "end": end.isoformat()}
                                  for hours, start, end in periods if hours == length]
                     for length in environments},
        "cross_length_overlaps": overlap,
    }


def advanced_metrics(initial, steps):
    metrics = episode_metrics(initial, steps)
    equity = np.array([initial["portfolio_value"], *[row["portfolio_value"] for row in steps]])
    returns = equity[1:] / equity[:-1] - 1
    mean, std = float(returns.mean()), float(returns.std())
    downside = float(np.sqrt(np.minimum(returns, 0) @ np.minimum(returns, 0) / len(returns)))
    fills = [row["trade"] for row in steps if row["trade"] is not None]
    fees_and_slippage = metrics["fees"] + metrics["slippage"]
    return {
        **metrics,
        "annualized_volatility": std * np.sqrt(ANNUAL_HOURS),
        "sharpe": mean / std * np.sqrt(ANNUAL_HOURS) if std > 0 else None,
        "sortino": mean / downside * np.sqrt(ANNUAL_HOURS) if downside > 0 else None,
        "total_cost": fees_and_slippage,
        "trades_per_day": metrics["trades"] * 24 / len(steps),
        "turnover": sum(fill["execution_price"] * fill["quantity"] for fill in fills) / float(equity[:-1].mean()),
        "average_btc_position_usd": float(np.mean([row["btc"] * row["price"] for row in steps])),
        "hold_share": metrics["actions"]["hold"] / len(steps),
    }


def benchmark_signals(candles):
    times = pd.DatetimeIndex(candles["timestamp"]) + HOUR
    close = pd.Series(candles["close"].to_numpy(), index=times)
    blocks = []
    for _, segment in close.groupby(times.to_series().diff().ne(HOUR).cumsum()):
        short, long = segment.rolling(20).mean(), segment.rolling(50).mean()
        changes = segment.diff()
        gains = changes.clip(lower=0).rolling(14).mean()
        losses = (-changes.clip(upper=0)).rolling(14).mean()
        momentum = (gains / (gains + losses)).mask((gains + losses).eq(0), 0.5)
        blocks.append(pd.DataFrame({"sma_long": short.gt(long), "rsi": momentum}, index=segment.index))
    return pd.concat(blocks)


def target_episode(env, start, choose_target):
    _, initial = env.reset(options={"start_time": start})
    info = initial
    steps = []
    finished = False
    while not finished:
        target = choose_target(info, len(steps))
        if target is None:
            _, reward, terminal, truncated, info = env.step(HOLD)
            action = HOLD
        else:
            _, reward, terminal, truncated, info = env.step_target(target)
            action = info["action"]
        steps.append({**info, "action": action, "reward": reward})
        finished = terminal or truncated
    return initial, steps


def benchmarks(env, start, signals):
    result = {
        "Cash": run_episode(env, lambda *_: HOLD, start),
        "Buy and hold": target_episode(env, start, lambda _, i: 1.0 if i == 0 else None),
        "SMA 20/50": target_episode(env, start, lambda row, _: float(signals.loc[row["timestamp"], "sma_long"])),
        "RSI 30/70": target_episode(env, start, lambda row, _: rsi_target(signals.loc[row["timestamp"], "rsi"])),
    }
    for allocation in (0.25, 0.5, 0.75):
        result[f"Fixed {allocation:.0%} BTC"] = target_episode(
            env, start, lambda row, i, target=allocation: fixed_target(row, i, target)
        )
    for seed in RANDOM_SEEDS:
        result[f"Random {seed}"] = run_random_episode(env, seed=seed, options={"start_time": start})
    return result


def fixed_target(row, step, target):
    exposure = row["btc"] * row["price"] / row["portfolio_value"]
    if step == 0 or (step % 24 == 0 and abs(exposure - target) >= 0.05):
        return target
    return None


def rsi_target(value):
    if value < 0.30:
        return 1.0
    if value > 0.70:
        return 0.0
    return None


def environments(candles, processor, settings, *, lengths=LENGTHS, cost_multiple=1):
    return {
        length: CryptoTradingEnvV1(
            candles, processor, mode="validation", **{
                **settings, "episode_steps": length,
                "fee": settings["fee"] * cost_multiple,
                "slippage": settings["slippage"] * cost_multiple,
            },
        )
        for length in lengths
    }


def mean_metrics(rows):
    averaged = {}
    for key, value in rows[0].items():
        if isinstance(value, dict):
            averaged[key] = {action: float(np.mean([row[key][action] for row in rows])) for action in value}
        elif key not in ("start_utc", "end_utc"):
            defined = [row[key] for row in rows if row[key] is not None]
            averaged[key] = float(np.mean(defined)) if defined else None
    return averaged


def seed_statistics(rows):
    return {
        key: describe([row[key] for row in rows]) if not isinstance(value, dict)
        else {action: describe([row[key][action] for row in rows]) for action in value}
        for key, value in rows[0].items()
    }


def describe(values):
    defined = [value for value in values if value is not None]
    if not defined:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {
        "n": len(defined), "mean": float(np.mean(defined)), "median": float(np.median(defined)),
        "std": float(np.std(defined, ddof=1)) if len(defined) > 1 else None,
        "min": min(defined), "max": max(defined),
    }

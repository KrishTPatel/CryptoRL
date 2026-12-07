"""Replay and learned-patience diagnostics, using the same five-minute marks."""

from collections import Counter
from itertools import groupby
from math import sqrt

import numpy as np
import pandas as pd

from cryptorl.inference import distribution
from cryptorl.paper_trading.engine import target_action
from cryptorl.v7.data import BAR
from cryptorl.v7.environment import LOOKBACK, TradingV7
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor


def quantiles(values):
    return dict(zip(("p10", "median", "p90"), map(float, np.quantile(values, [.1, .5, .9])))) if len(values) else None


def replay(env, pick, index):
    obs, initial = env.reset(options={"index": index})
    steps = []
    for step in range(env.steps):
        action, probability, fraction = pick(env, obs, step)
        obs, _, _, _, info = env.advance(action, fraction=fraction)
        steps.append({**info, "probabilities": probability})
    return {"initial": initial, "steps": steps, "metrics": metrics(steps)}


def metrics(steps):
    df = pd.DataFrame(steps)
    marks = np.r_[10_000., df.equity]
    returns = np.diff(marks) / marks[:-1]
    vol = returns.std()
    down = np.sqrt(np.mean(np.minimum(returns, 0.) ** 2))
    fills = [(index, row["fill"]) for index, row in enumerate(steps) if row["fill"] is not None]
    gaps = [5*(right[0]-left[0]) for left, right in zip(fills, fills[1:])]
    reversals = sum(right[0]-left[0] <= 3 and left[1]["side"] != right[1]["side"]
                    for left, right in zip(fills, fills[1:]))
    regimes = {}
    context = df.price / df.price.shift(288) - 1
    realized = df.market_return.rolling(288, min_periods=288).std()
    masks = {"rising": context.gt(.01), "falling": context.lt(-.01),
             "sideways": context.abs().le(.01), "high_volatility": realized.ge(.002)}
    for name, mask in masks.items():
        bars = df[mask]
        regimes[name] = {
            "bars": len(bars),
            "mean_btc_exposure": float(bars.exposure.mean()) if len(bars) else None,
            "trades_per_day": float(288 * bars.fill.notna().mean()) if len(bars) else None,
            "action_rates": {label: float(bars.action.eq(code).mean())
                             for code, label in enumerate(("hold", "buy", "sell"))} if len(bars) else None,
        }
    rates = {label: float(df.action.eq(code).mean()) for code, label in enumerate(("hold", "buy", "sell"))}
    rate = len(fills) * 288 / len(steps)
    flags = [f"always_{label}" for label, value in rates.items() if value == 1.]
    flags.extend(label for label, flag in (("permanent_cash", df.exposure.le(.01).all()),
                                          ("permanent_btc", df.exposure.ge(.99).all()),
                                          ("constant_allocation", df.exposure.max()-df.exposure.min() <= .01),
                                          ("excessive_trading", rate >= 144)) if flag)
    streaks = Counter(sum(1 for _ in block) for action, block in groupby(df.action) if action == 0)
    probs = np.array([row["probabilities"] for row in steps if row["probabilities"] is not None])
    return {"final_equity": float(marks[-1]), "net_return": float(marks[-1]/marks[0]-1), "max_drawdown": float(df.drawdown.max()),
            "sharpe": float(sqrt(105120)*returns.mean()/vol) if vol else None,
            "sortino": float(sqrt(105120)*returns.mean()/down) if down else None,
            "fees": sum(fill["fee"] for _, fill in fills), "slippage": sum(fill["slippage"] for _, fill in fills),
            "turnover": float(df.turnover.sum()), "action_rates": rates, "trades": len(fills),
            "trades_per_day": rate, "average_minutes_between_trades": float(np.mean(gaps)) if gaps else None,
            "median_minutes_between_trades": float(np.median(gaps)) if gaps else None,
            "hold_streak_distribution": dict(streaks), "regimes": regimes, "mean_exposure": float(df.exposure.mean()),
            "rapid_fill_reversals": reversals, "degeneracy": flags,
            "actor_entropy": float((-probs*np.log(np.maximum(probs, 1e-12))).sum(axis=1).mean()) if probs.size else None,
            "reward": quantiles(df.reward), "reward_parts": {
                key: quantiles([row["reward_parts"][key] for row in steps]) for key in steps[0]["reward_parts"]}}


def policy(model):
    def choose(env, obs, step):
        action, probs, _ = distribution(model, obs)
        return action, probs, .25
    return choose


def benchmark(name, seed, reference=None):
    rng = np.random.default_rng(seed)
    matched = set()
    if name == "frequency_match":
        occupied = {index for index, row in enumerate(reference["steps"]) if row["fill"]}
        matched = set(rng.choice(len(reference["steps"]), len(occupied), replace=False))

    def choose(env, obs, step):
        if name == "cash":
            return 0, None, 0.
        if name == "random5":
            return int(rng.integers(3)), None, .25
        if name == "frequency_match":
            if step not in matched:
                return 0, None, 0.
            return (int(rng.integers(1, 3)) if env.btc and env.cash else 1 if env.cash else 2), None, .25
        if name == "exposure_match":
            if step:
                return 0, None, 0.
            target = reference["metrics"]["mean_exposure"]
            price_ratio = env.closes[env.i+1:env.i+1+env.steps] / (
                env.opens[env.i+1] * (1 + .001*env.costs) * (1 + .0005*env.costs)
            )
            lo, hi = 0., 1.
            for _ in range(40):
                mid = (lo + hi) / 2
                btc = mid * price_ratio
                if np.mean(btc / (1 - mid + btc)) < target:
                    lo = mid
                else:
                    hi = mid
            return (1, None, (lo + hi) / 2) if target else (0, None, 0.)
        if name == "buy_hold":
            return (1, None, 1.) if step == 0 else (0, None, 0.)
        if name == "sma":
            target = float(env.raw.iloc[env.i].sma_20_relative < 0)
        elif name == "rsi":
            value = env.raw.iloc[env.i].rsi_14
            return (1 if value < .3 else 2 if value > .7 else 0), None, .25
        else:
            target = int(name[5:])/100
            exposure = obs[-4]
            if step and ((env.times.iloc[env.i]+BAR).hour != 0 or (env.times.iloc[env.i]+BAR).minute != 0
                         or abs(exposure-target) < .05):
                return 0, None, 0.
        # Use completed close to size the decision. The next open is only used by execution.
        action, fraction = target_action(env.cash, env.btc, env.closes[env.i], target,
                                         .001*env.costs, .0005*env.costs)
        return action, None, fraction

    return choose


def hourly_windows(history, processor: FeatureProcessor):
    groups = history.set_index("timestamp").resample("h")
    hours = groups.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    hours = hours.loc[groups.size().eq(12)].reset_index()
    dates, windows = processor.observations(hours)
    return dict(zip(dates, windows))


def frozen_v4(model, windows):
    peak = 10_000.
    last = 0

    def choose(env: TradingV7, obs, step):
        nonlocal peak, last
        boundary = env.times.iloc[env.i] + BAR
        if boundary.minute:
            return 0, None, .25
        peak = max(peak, env.equity)
        if boundary.hour % 12:
            return 0, None, .25
        if boundary not in windows:
            raise ValueError(f"Missing warmed hourly input for V4 at {boundary}")
        state = np.array([obs[-5], obs[-4], obs[-3], 1-env.equity/peak, last], dtype=np.float32)
        last, probs, _ = distribution(model, np.concatenate((windows[boundary].ravel(), state)))
        return last, probs, .25

    return choose

"""Hourly financial histories and decision-level summaries for Phase 8."""

import math

import numpy as np

from old_versions.bitcoin.shared.phase5_validation import advanced_metrics, target_episode
from old_versions.bitcoin.V1.trading_env_v1 import BUY, HOLD, SELL


ANNUAL_HOURS = 8760


def policy_episode(env, policy, start, *, choose=None):
    obs, initial = env.reset(options={"start_time": start})
    rows, decisions = [], []
    while True:
        action = int(policy.predict(obs, deterministic=True)[0] if choose is None else choose(obs, len(decisions)))
        obs, reward, term, trunc, info = env.step(action)
        decisions.append(action)
        for i, row in enumerate(info["hourly"]):
            rows.append({**row, "action": action if i == 0 else HOLD})
        if term or trunc:
            return initial, rows, decisions


def metrics(initial, rows, decisions):
    from old_versions.bitcoin.V3.evaluate_ppo_v3 import episode_statistics

    result = episode_statistics(initial, rows) if "base_return_reward" in rows[0] else advanced_metrics(initial, rows)
    fills = [i for i, row in enumerate(rows) if row["trade"] is not None]
    exposed = np.array([row["btc"] > 1e-12 for row in rows], dtype=int)
    edges = np.flatnonzero(np.r_[0, exposed, 0][1:] != np.r_[0, exposed, 0][:-1])
    marked_exposure = np.array([row["btc"] * row["price"] / row["portfolio_value"] for row in rows])
    btc_returns = np.asarray([row["price"] for row in rows]) / np.asarray(
        [initial["price"], *[row["price"] for row in rows[:-1]]]) - 1
    btc_move = rows[-1]["price"] / initial["price"] - 1
    volatility = float(btc_returns.std() * math.sqrt(ANNUAL_HOURS))
    result.update(
        decisions=len(decisions), market_hours=len(rows),
        hold_share=sum(action == HOLD for action in decisions) / len(decisions),
        actions={name: sum(action == number for action in decisions)
                 for name, number in (("hold", HOLD), ("buy", BUY), ("sell", SELL))},
        average_trade_notional=float(np.mean([
            rows[i]["trade"]["quantity"] * rows[i]["trade"]["execution_price"] for i in fills
        ])) if fills else 0.,
        average_holding_hours=float(np.mean(edges[1::2] - edges[::2])) if len(edges) else 0.,
        near_cash=float(marked_exposure.mean() <= .01),
        near_constant_exposure=float(marked_exposure.std() <= .02),
        btc_return=btc_move, btc_annualized_volatility=volatility,
    )
    return result


def regime_tags(row):
    move = row["btc_return"]
    vol = row["btc_annualized_volatility"]
    return (("rising" if move >= .05 else "falling" if move <= -.05 else "sideways"),
            "high-volatility" if vol >= .55 else "low-volatility")


def allocation_benchmark(hourly_env, start, interval, allocation):
    """Retrospective fixed target on the policy's decision clock."""
    def target(row, hour):
        exposure = row["btc"] * row["price"] / row["portfolio_value"]
        if hour == 0 or (hour % max(24, interval) == 0 and abs(exposure - allocation) >= .05):
            return allocation
        return None
    return target_episode(hourly_env, start, target)

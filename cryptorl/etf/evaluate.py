"""Deterministic replay and identical accounting for all comparators."""

from itertools import groupby

import numpy as np
import pandas as pd

from cryptorl.etf.env import INITIAL

BENCHMARKS = ("Cash", "SPY buy and hold", "QQQ buy and hold", "Equal buy and hold",
              "Monthly equal weight", "Monthly 60-40", "Monthly momentum")


def benchmark(name, env):
    symbols = env.symbols
    n = len(symbols)
    cash = np.r_[np.zeros(n), 1.]
    equal = np.r_[np.full(n, 1/n), 0.]
    target = cash.copy()
    for symbol, weight in {"SPY": .6, "TLT": .4}.items():
        if symbol in symbols:
            target[symbols.index(symbol)] = weight
    target[-1] = 1-target[:-1].sum()

    def decide(obs, step):
        monthly = step == 0 or env.dates[env.i].month != env.dates[env.i+1].month
        if name == "Cash":
            return cash, 0.
        if name in ("SPY buy and hold", "QQQ buy and hold"):
            hold = cash.copy()
            symbol = name.split()[0]
            if symbol in symbols:
                hold[symbols.index(symbol)], hold[-1] = 1., 0.
            return hold, float(step == 0)
        if name == "Equal buy and hold":
            return equal, float(step == 0)
        if name == "Monthly equal weight":
            return equal, float(monthly)
        if name == "Monthly 60-40":
            return target, float(monthly)
        momentum = env.closes[env.i]/env.closes[env.i-60]-1
        chosen = np.argsort(momentum, kind="stable")[-min(2,n):]
        positive = chosen[momentum[chosen] > 0]
        weights = cash.copy()
        if len(positive):
            weights[positive], weights[-1] = 1/len(positive), 0.
        return weights, float(monthly)

    return decide


def metrics(rows, symbols):
    equity = np.r_[INITIAL, [row["equity"] for row in rows]]
    returns = equity[1:]/equity[:-1]-1
    n = len(returns)
    vol = returns.std()
    down = np.sqrt(np.mean(np.minimum(returns, 0)**2))
    cagr = float((equity[-1]/INITIAL)**(252/n)-1)
    drawdown = max(row["drawdown"] for row in rows)
    hit = np.flatnonzero([bool(row["trades"]) for row in rows])
    gaps = np.diff(hit)
    weights = np.array([row["weights"] for row in rows])
    context = pd.Series([row["market_return"] for row in rows]).add(1).rolling(20).apply(np.prod).sub(1)
    regimes = {}
    for label, masked in (("rising", context.gt(.01)), ("falling", context.lt(-.01))):
        regimes[label] = {"sessions": int(masked.sum()),
                          "mean_daily_return": float(returns[masked].mean()) if masked.any() else None,
                          "mean_cash": float(weights[masked, -1].mean()) if masked.any() else None}
    return dict(starting_equity=INITIAL, ending_equity=float(equity[-1]), net_return=float(equity[-1]/INITIAL-1),
                cagr=cagr, volatility=float(np.sqrt(252)*vol),
                sharpe=float(np.sqrt(252)*returns.mean()/vol) if vol else None,
                sortino=float(np.sqrt(252)*returns.mean()/down) if down else None,
                max_drawdown=drawdown, calmar=cagr/drawdown if drawdown else None,
                costs=sum(row["costs"] for row in rows), turnover=sum(row["turnover"] for row in rows),
                trades=sum(len(row["trades"]) for row in rows), rebalances=len(hit),
                rebalances_per_month=len(hit)*21/n,
                mean_sessions_between=float(gaps.mean()) if len(gaps) else None,
                median_sessions_between=float(np.median(gaps)) if len(gaps) else None,
                longest_no_trade=max((sum(1 for _ in g) for traded,g in groupby(bool(row["trades"]) for row in rows)
                                      if not traded), default=0),
                zero_intensity=sum(row["intensity"] == 0 for row in rows),
                allocation=dict(zip((*symbols,"USD"), weights.mean(axis=0).tolist())),
                regimes=regimes)


def replay(env, *, model=None, name=None):
    obs, _ = env.reset()
    pick = benchmark(name, env) if model is None else None
    rows = []
    for step in range(env.last-env.i):
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, info = env.step(action)
        else:
            target, intensity = pick(obs, step)
            obs, _, _, _, info = env.rebalance(target, intensity)
        rows.append(info)
    return {"metrics": metrics(rows, env.symbols), "replay": rows}

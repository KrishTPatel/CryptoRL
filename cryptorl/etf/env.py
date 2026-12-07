"""Long-only ETF allocation and next-open portfolio accounting."""

import gymnasium as gym
import numpy as np
import pandas as pd

from old_versions.bitcoin.shared.feature_processor import INDICATOR_HISTORY, _indicators

INITIAL = 10_000.
STANDARD = (.00025, .00025)
WARMUP = INDICATOR_HISTORY


def market_features(frame):
    close = frame.xs("close", axis=1, level=1)
    relative = close.pct_change(20)
    daily = close.pct_change()
    columns = {}
    for symbol in close:
        price = close[symbol]
        volume = frame[symbol].volume
        base = _indicators(frame[symbol])
        columns[symbol] = pd.DataFrame({
            "return1": daily[symbol], "return5": price.pct_change(5), "return20": relative[symbol],
            "return60": price.pct_change(60), "sma20": price / price.rolling(20).mean() - 1,
            "rsi14": base["rsi_14"], "macd_hist": base["macd_histogram_relative"],
            "vol20": daily[symbol].rolling(20).std(), "rel_volume20": volume / volume.rolling(20).mean() - 1,
            "relative_strength20": relative[symbol] - relative.mean(axis=1),
        })
    combined = pd.concat(columns, axis=1)
    return combined.replace([np.inf, -np.inf], np.nan)


def fit(frame):
    features = market_features(frame).dropna()
    if features.empty:
        raise ValueError("Insufficient training feature history")
    scale = features.std(ddof=0).clip(lower=1e-8)
    return {"mean": features.mean().tolist(), "scale": scale.tolist(),
            "columns": [list(key) for key in features.columns],
            "last_fit": str(features.index[-1].date())}


def project(signals):
    """Euclidean projection onto the unit simplex, including exact vertices."""
    descending = np.sort(signals)[::-1]
    sums = np.cumsum(descending) - 1
    support = np.flatnonzero(descending > sums / np.arange(1, len(signals)+1))[-1]
    return np.maximum(signals - sums[support] / (support+1), 0.)


class PortfolioEnv(gym.Env):
    def __init__(self, frame, normalizer, *, start=None, episode=None, cost=1, reward=(0., 0.), fee=STANDARD[0], slippage=STANDARD[1]):
        self.dates = frame.index
        self.symbols = tuple(frame.columns.get_level_values(0).unique())
        self.opens = frame.xs("open", axis=1, level=1).to_numpy()
        self.closes = frame.xs("close", axis=1, level=1).to_numpy()
        features = market_features(frame)
        if [list(key) for key in features.columns] != normalizer["columns"]:
            raise ValueError("ETF feature schema differs from the normalizer")
        self.market = ((features.to_numpy() - normalizer["mean"]) / normalizer["scale"]).astype(np.float32)
        self.eligible = np.flatnonzero(np.isfinite(self.market).all(axis=1))
        self.start = int(self.eligible[0] if start is None else self.dates.searchsorted(pd.Timestamp(start))-1)
        self.episode = episode
        if self.start < self.eligible[0] or self.start >= len(self.dates)-1 or (
            episode is not None and not 0 < episode < len(self.dates)-self.start
        ):
            raise ValueError("Insufficient causal lookback or episode coverage")
        self.fee, self.slip = fee*cost, slippage*cost
        if not 0 <= self.fee < 1 or not 0 <= self.slip < 1:
            raise ValueError("Invalid cost assumptions")
        self.reward_terms = reward
        n = len(self.symbols)
        self.action_space = gym.spaces.Box(-1, 1, (n+2,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.market.shape[1]+n+6,), np.float32)

    def observation(self):
        weights = np.r_[self.shares * self.closes[self.i], self.cash] / self.equity
        return np.r_[self.market[self.i], weights, np.log(self.equity/INITIAL), self.drawdown,
                     self.recent_turnover, self.recent_cost, min(self.age, 252)/252].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.i = self.start if self.episode is None else int(
            self.np_random.integers(self.start, len(self.dates)-self.episode))
        self.last = len(self.dates)-1 if self.episode is None else self.i+self.episode
        self.cash = self.equity = self.peak = INITIAL
        self.drawdown = self.recent_turnover = self.recent_cost = 0.
        self.shares = np.zeros(len(self.symbols))
        self.basis = np.zeros_like(self.shares)
        self.age = 0
        return self.observation(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all() or self.i >= self.last:
            raise ValueError("Invalid allocation action or finished episode")
        action = action.clip(-1, 1)
        return self.rebalance(project(action[:-1]), float(max(0., action[-1])), action.tolist())

    def rebalance(self, target, intensity, action=None):
        next_i = self.i+1
        opened, close = self.opens[next_i], self.closes[next_i]
        before = self.cash + self.shares @ opened
        values = self.shares * opened
        delta = (before * target[:-1] - values) * intensity
        trades = []
        gross = fees = slippage = realized = 0.
        for side in (-1, 1):
            order = np.maximum(side * delta, 0.)
            order[order < 1e-8] = 0.
            markup = (1+self.slip)*(1+self.fee)
            if side == 1 and order.sum() > 0:
                order *= min(1., self.cash/(order.sum()*markup))
            for j in np.flatnonzero(order > 0):
                reference = order[j]
                quantity = reference/opened[j]
                fill = opened[j]*(1+side*self.slip)
                notional = quantity * fill
                fee = notional * self.fee
                paid = side * notional + fee
                if side == -1:
                    removed = self.basis[j] * min(1., quantity/self.shares[j])
                    self.basis[j] -= removed
                    realized += -paid - removed
                else:
                    self.basis[j] += paid
                self.cash -= paid
                self.shares[j] += side * quantity
                trade_slippage = abs(fill-opened[j])*quantity
                gross += reference
                fees += fee
                slippage += trade_slippage
                trades.append(dict(symbol=self.symbols[j], side="Buy" if side == 1 else "Sell",
                                   quantity=float(quantity), price=float(fill), fee=float(fee),
                                   slippage=float(trade_slippage)))
        if self.cash < -1e-7 or self.shares.min() < -1e-10:
            raise ArithmeticError("Portfolio violates no borrowing or no short constraints")
        self.cash = max(0., self.cash)
        self.shares = self.shares.clip(min=0.)
        equity = self.cash + self.shares @ close
        self.peak = max(self.peak, equity)
        drawdown = 1-equity/self.peak
        base = 100*np.log(equity/self.equity)
        turnover = gross/before
        cost = fees+slippage
        dd_inc = max(0., drawdown-self.drawdown)
        turnover_penalty = self.reward_terms[0]*turnover
        drawdown_penalty = self.reward_terms[1]*dd_inc
        market_return = float(np.mean(close/self.closes[self.i]-1))
        relative_penalty = self.reward_terms[2] * max(0., 100*np.log1p(market_return)-base) if len(self.reward_terms) == 3 else 0.
        reward = base-turnover_penalty-drawdown_penalty-relative_penalty
        info = dict(decision=str(self.dates[self.i].date()), date=str(self.dates[next_i].date()), equity=float(equity),
                    cash=float(self.cash), shares=self.shares.tolist(), weights=(np.r_[self.shares*close,self.cash]/equity).tolist(),
                    open=opened.tolist(), close=close.tolist(), target=target.tolist(), action=action, intensity=intensity,
                    turnover=float(turnover), costs=float(cost), fees=float(fees), slippage=float(slippage),
                    trades=trades, drawdown=float(drawdown), realized=float(realized),
                    unrealized=float(self.shares @ close-self.basis.sum()), basis=self.basis.tolist(),
                    base=float(base), reward=float(reward), drawdown_increment=float(dd_inc),
                    turnover_penalty=float(turnover_penalty), drawdown_penalty=float(drawdown_penalty),
                    market_return=market_return, relative_penalty=float(relative_penalty))
        self.i = next_i
        self.equity, self.drawdown = equity, drawdown
        self.recent_turnover = .9*self.recent_turnover + .1*turnover
        self.recent_cost = .9*self.recent_cost + .1*cost/before
        self.age = 0 if trades else self.age+1
        return self.observation(), float(reward), False, self.i == self.last, info

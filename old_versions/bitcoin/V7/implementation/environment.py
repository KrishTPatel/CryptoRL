"""Five-minute causal observations and unthrottled spot simulation."""

from dataclasses import asdict, dataclass
import math

import gymnasium as gym
import numpy as np
import pandas as pd

from cryptorl.portfolio import execute, mark
from cryptorl.v7.data import BAR, normalize
from old_versions.bitcoin.shared.feature_processor import FEATURES as LEGACY_FEATURES, INDICATOR_HISTORY, _indicators

FEATURES = ("return_5m", *LEGACY_FEATURES[1:-2], "volatility_24bars", "relative_volume_24bars")
LOOKBACK = 24
WARMUP = INDICATOR_HISTORY + LOOKBACK - 1
PORTFOLIO = ("cash_allocation", "btc_allocation", "net_return", "drawdown", "previous_action")
GAMMA = .999 ** (1/12)
GAE = .95 ** (1/12)  # Preserve the registered hourly GAE decay.


def features(frame):
    bars = frame.set_index("timestamp")
    pieces = []
    for _, block in bars.groupby(bars.index.to_series().diff().ne(BAR).cumsum()):
        if len(block) >= INDICATOR_HISTORY:
            values = _indicators(block).set_axis(FEATURES, axis=1)
            pieces.append(values)
    if not pieces:
        return pd.DataFrame(columns=FEATURES, index=bars.index[:0], dtype=float)
    return pd.concat(pieces).replace([np.inf, -np.inf], np.nan).dropna()


def fit(train):
    rows = features(train)
    if len(rows) < LOOKBACK:
        raise ValueError("Training requires a warmed five-minute feature window")
    scale = rows.std(ddof=0)
    return {"features": list(FEATURES), "lookback": LOOKBACK, "mean": rows.mean().tolist(),
            "scale": scale.mask(scale.le(1e-12), 1.).tolist(), "training_rows": len(rows),
            "last_fit_available_at": (rows.index[-1]+BAR).isoformat()}


@dataclass(frozen=True)
class Reward:
    turnover: float = 0.
    frequency: float = 0.
    drawdown: float = 0.
    loss: float = 0.

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0 for value in asdict(self).values()):
            raise ValueError("Reward coefficients must be finite and nonnegative")

    def components(self, previous, following, turnover, filled, old_dd, new_dd):
        base = 100 * math.log(following / previous)
        return {"base": base, "turnover": self.turnover * turnover,
                "frequency": self.frequency * filled, "drawdown": self.drawdown * max(0., new_dd-old_dd),
                "loss": self.loss * max(0., -base)}


class TradingV7(gym.Env):
    def __init__(self, frame, normalizer, *, steps=864, training=False, reward=Reward(), costs=1):
        if steps <= 0 or costs not in (0, 1, 2):
            raise ValueError("Invalid episode length or cost scenario")
        self.frame, _ = normalize(frame, frame.timestamp.min(), frame.timestamp.max()+BAR)
        self.times = self.frame.timestamp
        self.opens, self.closes = (self.frame[name].to_numpy(float) for name in ("open", "close"))
        scaled = features(self.frame)
        if normalizer["features"] != list(FEATURES) or normalizer["lookback"] != LOOKBACK:
            raise ValueError("Incompatible V7 normalizer")
        mean, scale = (np.asarray(normalizer[k]) for k in ("mean", "scale"))
        if mean.shape != (len(FEATURES),) or scale.shape != mean.shape or not (
            np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()
        ):
            raise ValueError("Invalid V7 normalizer")
        self.market = ((scaled - mean) / scale).reindex(self.times).to_numpy(dtype=np.float32)
        self.raw = scaled.reindex(self.times)
        self.steps, self.training, self.reward_model, self.costs = steps, training, reward, costs
        # Compute consecutive usable feature rows ending at i and remaining future bars after i.
        valid = np.isfinite(self.market).all(axis=1)
        contiguous = self.times.diff().eq(BAR).to_numpy()
        back = np.zeros(len(valid), dtype=int)
        ahead = np.zeros(len(valid), dtype=int)
        for i, ok in enumerate(valid):
            back[i] = (back[i-1] if contiguous[i] else 0) + 1 if ok else 0
        for i in range(len(valid)-2, -1, -1):
            if contiguous[i+1] and valid[i+1]:
                ahead[i] = ahead[i+1] + 1
        self.starts = np.flatnonzero((back >= LOOKBACK) & (ahead >= steps))
        if not len(self.starts):
            raise ValueError(f"No contiguous warmed segment for {steps} steps")
        self.action_space = gym.spaces.Discrete(3)
        n = len(FEATURES) * LOOKBACK
        self.observation_space = gym.spaces.Box(
            np.array([-np.inf]*n + [0, 0, -1, 0, 0], dtype=np.float32),
            np.array([np.inf]*n + [1, 1, np.inf, 1, 2], dtype=np.float32),
        )
        self.done = True

    def _observation(self):
        state = (self.cash/self.equity, self.btc*self.closes[self.i]/self.equity,
                 self.equity/10_000.-1, self.drawdown, self.previous_action)
        return np.concatenate((self.market[self.i-LOOKBACK+1:self.i+1].ravel(), np.asarray(state, np.float32)))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.i = int(options.get("index", self.np_random.choice(self.starts) if self.training else self.starts[0]))
        if self.i not in self.starts:
            raise ValueError("Episode start crosses a gap or boundary")
        self.cash = self.equity = self.peak = 10_000.
        self.btc = self.basis = self.drawdown = 0.
        self.previous_action = self.age = self.holds = 0
        self.last_fill = None
        self.done = False
        return self._observation(), {"timestamp": (self.times.iloc[self.i]+BAR).isoformat()}

    def step(self, action):
        return self.advance(action)

    def advance(self, action, *, fraction=.25):
        if self.done or not self.action_space.contains(action) or not 0 <= fraction <= 1:
            raise ValueError("Reset before stepping and supply a valid action and fraction")
        current = self.i
        self.i += 1
        self.age += 1
        opened = self.opens[self.i]
        pre_trade = self.cash + self.btc * opened
        fee, slip = .001 * self.costs, .0005 * self.costs
        fill = execute(self.cash, self.btc, self.basis, action, opened, fraction, fee, slip) if fraction else None
        turnover = 0.
        if fill is not None:
            self.cash, self.btc, self.basis = fill.cash, fill.btc, fill.basis
            turnover = fill.notional / pre_trade
            self.last_fill = self.age
        price = self.closes[self.i]
        values = mark(self.cash, self.btc, self.basis, 10_000., price, self.peak)
        drawdown_increment = max(0., values["drawdown"] - self.drawdown)
        parts = self.reward_model.components(self.equity, values["equity"], turnover, int(fill is not None),
                                             self.drawdown, values["drawdown"])
        reward = parts["base"] - sum(value for key, value in parts.items() if key != "base")
        self.equity, self.peak, self.drawdown = (values[key] for key in ("equity", "peak", "drawdown"))
        self.previous_action = int(action)
        self.holds = self.holds + 1 if action == 0 else 0
        self.done = self.age == self.steps
        info = {"decision_at": (self.times.iloc[current]+BAR).isoformat(),
                "mark_at": (self.times.iloc[self.i]+BAR).isoformat(), "price": price,
                "market_return": price/self.closes[current]-1,
                "ohlc": [opened, float(self.frame.high.iat[self.i]), float(self.frame.low.iat[self.i]), price],
                "drawdown_increment": drawdown_increment, "cash": self.cash, "btc": self.btc,
                "turnover": turnover, "action": int(action), "reward": reward,
                "reward_parts": parts, "hold_streak": self.holds,
                "minutes_since_fill": None if self.last_fill is None else 5*(self.age-self.last_fill),
                "fill": None if fill is None else {"execution_at": self.times.iloc[self.i].isoformat(),
                                                     "reference_open": opened, **asdict(fill)}, **values}
        return self._observation(), reward, False, self.done, info

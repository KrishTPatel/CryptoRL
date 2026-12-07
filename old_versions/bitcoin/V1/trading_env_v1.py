"""PPO V1 environment for long-only, hourly BTC/USD simulation."""

import math

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from old_versions.bitcoin.shared.reward_components import PortfolioReward

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_training_data, load_training_partition
from old_versions.bitcoin.shared.feature_processor import DEFAULT_PARAMETERS, FeatureProcessor
from old_versions.bitcoin.shared.historical_data import HOUR


HOLD, BUY, SELL = range(3)
PORTFOLIO_FEATURES = (
    "cash_allocation", "btc_allocation", "cumulative_return", "drawdown", "previous_action",
)
FLOAT32_MAX = float(np.finfo(np.float32).max)


class CryptoTradingEnvV1(gym.Env):
    """Observe a completed hour, fill at the following open, mark at its close."""

    metadata = {"render_modes": []}

    def __init__(
        self, candles, processor, *, mode="train", episode_steps=1440, initial_cash=10_000.0,
        transaction_fraction=0.25, fee=0.001, slippage=0.0005, reward_config=None,
    ):
        super().__init__()
        if mode not in ("train", "validation"):
            raise ValueError("Mode must be train or validation")
        if type(episode_steps) is not int or episode_steps < 1:
            raise ValueError("episode_steps must be a positive integer")
        self.mode, self.episode_steps = mode, episode_steps
        self.initial_cash = float(initial_cash)
        self.transaction_fraction = float(transaction_fraction)
        self.fee, self.slippage = float(fee), float(slippage)
        self.reward_model = PortfolioReward(**reward_config) if reward_config is not None else None
        if not math.isfinite(self.initial_cash) or self.initial_cash <= 0:
            raise ValueError("initial_cash must be finite and positive")
        if not 0 < self.transaction_fraction <= 1:
            raise ValueError("transaction_fraction must be in (0, 1]")
        if not (0 <= self.fee < 1 and 0 <= self.slippage < 1):
            raise ValueError("fee and slippage must be in [0, 1)")

        columns = ["timestamp", "open", "close", "volume"]
        if getattr(processor, "requires_ohlcv", False):
            columns.extend(("high", "low"))
        frame = candles[columns].copy()
        unit = "s" if pd.api.types.is_numeric_dtype(frame["timestamp"]) else None
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, unit=unit)
        for field in ("open", "close"):
            frame[field] = pd.to_numeric(frame[field], errors="coerce").astype(float)
        invalid_open = ~np.isfinite(frame["open"]) | frame["open"].le(0)
        frame.loc[invalid_open, "close"] = np.nan
        self._history_candles = processor.required_candles
        self._times, self._windows = processor.observations(frame)
        prices = frame.set_index("timestamp").loc[self._times - HOUR]
        self._opens = prices["open"].to_numpy(dtype=float)
        self._closes = prices["close"].to_numpy(dtype=float)
        market_size = int(np.prod(self._windows.shape[1:]))

        # A segment has a feature window for every hour from its first observation
        # through its last, so consecutive indices also identify executable bars.
        breaks = np.flatnonzero(self._times[1:] - self._times[:-1] != HOUR) + 1
        edges = np.r_[0, breaks, len(self._times)]
        self._segment_ends = np.repeat(edges[1:] - 1, np.diff(edges))
        indices = np.arange(len(self._times))
        self._starts = indices[self._segment_ends - indices >= episode_steps]
        if not len(self._starts):
            raise ValueError(f"No contiguous warmed segment can support {episode_steps} steps")

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([-FLOAT32_MAX] * market_size + [0, 0, -1, 0, HOLD], dtype=np.float32),
            high=np.array([FLOAT32_MAX] * market_size + [1, 1, FLOAT32_MAX, 1, SELL], dtype=np.float32),
            dtype=np.float32,
        )
        self._finished = True
        self._trades = []

    @classmethod
    def from_split(cls, mode="train", *, directory=SPLIT_DIR, parameters=DEFAULT_PARAMETERS, **kwargs):
        """Create an environment from the verified training or validation partition."""
        if mode == "train":
            candles = load_training_partition(directory)
        elif mode == "validation":
            _, candles = load_training_data(directory)
        else:
            raise ValueError("Mode must be train or validation")
        return cls(candles, FeatureProcessor.load(parameters), mode=mode, **kwargs)

    @property
    def trade_log(self):
        """Return copies of all simulated fills since the last reset."""
        return tuple(trade.copy() for trade in self._trades)

    def evaluation_starts(self):
        """Return deterministic episode starts with disjoint market history."""
        if getattr(self, "_evaluation_schedule", None) is not None:
            return self._evaluation_schedule
        starts = []
        next_start = 0
        for index in self._starts:
            if index >= next_start:
                starts.append(self._times[index])
                next_start = index + self.episode_steps + self._history_candles
        return tuple(starts)

    def _observation(self):
        value = self.portfolio_value
        portfolio = np.array([
            self.cash / value,
            (self.btc * self._closes[self._index]) / value,
            min(self.portfolio_value / self.initial_cash - 1, FLOAT32_MAX),
            self.drawdown,
            self.previous_action,
        ], dtype=np.float32)
        return np.concatenate((self._windows[self._index].ravel(), portfolio))

    def _info(self):
        return {
            "timestamp": self._times[self._index],
            "price": float(self._closes[self._index]),
            "cash": self.cash,
            "btc": self.btc,
            "portfolio_value": self.portfolio_value,
            "peak_portfolio_value": self.peak_portfolio_value,
            "drawdown": self.drawdown,
            "max_drawdown": self.max_drawdown,
            "total_fees": self.total_fees,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        start_time = (options or {}).get("start_time")
        if start_time is not None:
            index = self._times.get_indexer([pd.to_datetime(start_time, utc=True)])[0]
            if index not in self._starts:
                raise ValueError("start_time must be an eligible UTC candle close")
        elif self.mode == "train":
            index = int(self.np_random.choice(self._starts))
        else:
            index = int(self._starts[0])
        self._index = index
        self._steps = 0
        self._finished = False
        self.cash = self.portfolio_value = self.peak_portfolio_value = self.initial_cash
        self.btc = self.drawdown = self.max_drawdown = self.total_fees = 0.0
        self.previous_action = HOLD
        self._trades = []
        return self._observation(), self._info()

    def reward_fn(self, previous_value, new_value):
        """Net log return in percentage points, including execution costs."""
        return 100.0 * (math.log(new_value) - math.log(previous_value))

    def step(self, action):
        return self._execute(action, self.transaction_fraction)

    def step_target(self, target, *, threshold=0.0):
        """Execute a benchmark's target BTC allocation at the next open."""
        if self._finished:
            raise RuntimeError("Reset the environment before stepping")
        if not 0 <= target <= 1:
            raise ValueError("Target allocation must be in [0, 1]")
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be in [0, 1]")
        price = float(self._opens[self._index + 1])
        btc_value = self.btc * price
        equity = self.cash + btc_value
        pre_allocation = btc_value / equity
        deviation = abs(target - pre_allocation)
        tolerance = 1e-12
        satisfied = deviation <= tolerance
        below_threshold = not satisfied and deviation < threshold - tolerance
        difference = target * equity - btc_value
        if satisfied or below_threshold:
            action, fraction = HOLD, 0.0
        elif difference > 0 and self.cash > 0:
            cost = price * (1 + self.slippage) * (1 + self.fee)
            quantity = difference / (price + target * (cost - price))
            action, fraction = BUY, 1.0 if target == 1 else min(1.0, quantity * cost / self.cash)
        elif difference < 0 and self.btc > 0:
            proceeds = price * (1 - self.slippage) * (1 - self.fee)
            quantity = -difference / (price + target * (proceeds - price))
            action, fraction = SELL, 1.0 if target == 0 else min(1.0, quantity / self.btc)
        else:
            action, fraction = HOLD, 0.0
        obs, reward, term, trunc, info = self._execute(action, fraction)
        post_value = self.btc * price
        post_allocation = post_value / (self.cash + post_value)
        details = {
            "target_allocation": target,
            "pre_execution_allocation": pre_allocation,
            "post_execution_allocation": post_allocation,
            "allocation_tracking_error": abs(post_allocation - target),
            "skipped_threshold": below_threshold,
            "target_already_satisfied": satisfied,
        }
        if info["trade"] is not None:
            self._trades[-1].update(details)
            info["trade"].update(details)
        return obs, reward, term, trunc, {**info, **details, "action": action}

    def _execute(self, action, fraction):
        if self._finished:
            raise RuntimeError("Reset the environment before stepping")
        if not self.action_space.contains(action):
            raise ValueError("Invalid action")
        action = int(action)
        index = self._index + 1
        opening, closing = float(self._opens[index]), float(self._closes[index])
        cash, btc = self.cash, self.btc
        quantity = fee = 0.0
        execution_price = opening
        if action == BUY:
            budget = cash * fraction
            notional = budget / (1 + self.fee)
            execution_price = opening * (1 + self.slippage)
            quantity = notional / execution_price
            if quantity > 0:
                fee = budget - notional
                cash -= budget
                btc += quantity
        elif action == SELL:
            quantity = btc * fraction
            if quantity > 0:
                execution_price = opening * (1 - self.slippage)
                notional = quantity * execution_price
                fee = notional * self.fee
                cash += notional - fee
                btc -= quantity

        value = cash + btc * closing
        open_value = cash + btc * opening
        slippage_cost = quantity * abs(execution_price - opening)
        if (
            not all(map(math.isfinite, (cash, btc, value, open_value, fee, execution_price,
                                       self.total_fees + fee, slippage_cost)))
            or value <= 0 or execution_price <= 0
        ):
            raise ValueError("Prices or balances exceeded the simulator's numeric range")
        peak = max(self.peak_portfolio_value, value)
        drawdown = 1 - value / peak
        reward = self.reward_fn(self.portfolio_value, value)
        components = {}
        if self.reward_model is not None:
            pre_trade_equity = self.cash + self.btc * opening
            notional = quantity * execution_price
            components = self.reward_model.calculate(
                self.portfolio_value, value, pre_trade_equity, notional, self.drawdown, drawdown
            )
            components.update(pre_trade_equity=pre_trade_equity, executed_notional=notional,
                              step_fee=fee, step_slippage=slippage_cost)
            reward = components["shaped_reward"]
        self._index = index
        self._steps += 1
        self.cash, self.btc, self.portfolio_value = cash, btc, value
        self.total_fees += fee
        self.peak_portfolio_value = peak
        self.drawdown = drawdown
        self.max_drawdown = max(self.max_drawdown, self.drawdown)
        self.previous_action = action
        terminated = bool(index == self._segment_ends[index])
        truncated = self._steps == self.episode_steps and not terminated
        self._finished = terminated or truncated

        info = self._info()
        info.update(components)
        info["trade"] = None
        if quantity > 0:
            trade = {
                **self._info(),
                "timestamp": self._times[index] - HOUR,
                "mark_timestamp": self._times[index],
                "side": "buy" if action == BUY else "sell",
                "execution_price": execution_price,
                "reference_open": opening,
                "quantity": quantity,
                "fee": fee,
                "slippage_cost": slippage_cost,
                "equity_at_open": open_value,
            }
            self._trades.append(trade)
            info["trade"] = trade.copy()
        return self._observation(), reward, terminated, truncated, info

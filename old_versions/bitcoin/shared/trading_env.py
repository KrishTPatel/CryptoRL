import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


class CryptoTradingEnv(gym.Env):
    """Long-only spot BTC environment with random-baseline-friendly discrete actions."""
    metadata = {'render_modes': []}

    def __init__(self, data, initial_cash=10_000.0, fee=0.001, slippage=0.0005):
        super().__init__()
        if isinstance(data, dict):
            close = data['close']
        elif isinstance(data, pd.DataFrame):
            close = data['close']
        elif isinstance(data, np.ndarray):
            close = data
        else:
            raise TypeError('data must be a pandas DataFrame, dict, or numpy array of close prices')

        close_series = pd.to_numeric(close, errors='raise')
        self.prices = close_series.to_numpy(dtype=np.float64) if hasattr(close_series, 'to_numpy') else np.asarray(close_series, dtype=np.float64)
        if len(self.prices) < 2 or not np.all(np.isfinite(self.prices)) or np.any(self.prices <= 0):
            raise ValueError('Need at least two positive, finite closing prices')
        self.initial_cash = float(initial_cash)
        self.fee = float(fee)
        self.slippage = float(slippage)
        self.action_space = spaces.Discrete(3)  # 0 buy, 1 hold, 2 sell
        # BTC return, fraction cash, fraction BTC, current drawdown
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)
        self.reset()

    def _value(self, price):
        return self.cash + self.btc * price

    def _obs(self):
        price = self.prices[self.i]
        value = self._value(price)
        ret = 0.0 if self.i == 0 else price / self.prices[self.i - 1] - 1
        return np.array([ret, self.cash / value, self.btc * price / value,
                         1 - value / self.peak], dtype=np.float32)

    def state_vector(self):
        return self._obs().copy()

    def reward_fn(self, before, after, new_peak, new_dd, previous_drawdown):
        return 100 * np.log(after / before) - 2 * max(0, new_dd - previous_drawdown)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.i = 0
        self.cash = self.initial_cash
        self.btc = 0.0
        self.peak = self.initial_cash
        self.drawdown = 0.0
        return self._obs(), {'portfolio_value': self.initial_cash}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError('Invalid action')
        price = self.prices[self.i]
        before = self._value(price)
        if action == 0:  # Spend 25% of cash, including fees.
            spend = self.cash * 0.25
            self.btc += (spend / (1 + self.fee)) / (price * (1 + self.slippage))
            self.cash -= spend
        elif action == 2:  # Sell 25% of BTC held.
            amount = self.btc * 0.25
            self.btc -= amount
            self.cash += amount * price * (1 - self.slippage) * (1 - self.fee)

        self.i += 1
        next_price = self.prices[self.i]
        after = self._value(next_price)
        new_peak = max(self.peak, after)
        new_dd = 1 - after / new_peak
        previous_drawdown = self.drawdown
        reward = self.reward_fn(before, after, new_peak, new_dd, previous_drawdown)
        self.peak, self.drawdown = new_peak, new_dd
        terminated = self.i == len(self.prices) - 1
        return self._obs(), float(reward), terminated, False, {
            'portfolio_value': after, 'cash': self.cash, 'btc': self.btc,
            'price': next_price, 'drawdown': new_dd,
        }


if __name__ == "__main__":
    from old_versions.bitcoin.shared.live_prices import show_live_prices

    show_live_prices()

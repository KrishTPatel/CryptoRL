"""PPO V2 discrete target allocation environment."""

from gymnasium import spaces
import numpy as np

from old_versions.bitcoin.V1.trading_env_v1 import PORTFOLIO_FEATURES, CryptoTradingEnvV1


TARGETS = tuple(i / 10 for i in range(11))
PORTFOLIO_FEATURES_V2 = (*PORTFOLIO_FEATURES[:-1], "previous_requested_btc_allocation")


class CryptoTradingEnvV2(CryptoTradingEnvV1):
    def __init__(self, candles, processor, *, rebalance_threshold=0.05, **kwargs):
        self.rebalance_threshold = float(rebalance_threshold)
        if not 0 <= self.rebalance_threshold <= 1:
            raise ValueError("rebalance_threshold must be in [0, 1]")
        super().__init__(candles, processor, **kwargs)
        self.action_space = spaces.Discrete(len(TARGETS))
        high = self.observation_space.high.copy()
        high[-1] = 1.0
        self.observation_space = spaces.Box(self.observation_space.low, high, dtype=np.float32)
        self.previous_target = 0.0

    def _observation(self):
        observation = super()._observation()
        observation[-1] = self.previous_target
        return observation

    def reset(self, *, seed=None, options=None):
        self.previous_target = 0.0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Invalid target action")
        target = TARGETS[int(action)]
        _, reward, terminated, truncated, info = super().step_target(target, threshold=self.rebalance_threshold)
        self.previous_target = target
        return self._observation(), reward, terminated, truncated, {
            **info, "target_action": int(action),
        }

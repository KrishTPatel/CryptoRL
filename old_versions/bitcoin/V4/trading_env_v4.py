"""V1 incremental actions at a configurable cadence on an hourly market clock."""

import math

from old_versions.bitcoin.V1.trading_env_v1 import HOLD, CryptoTradingEnvV1


INTERVALS = (1, 4, 12, 24)


class CryptoTradingEnvV4(CryptoTradingEnvV1):
    def __init__(self, candles, processor, *, decision_hours=1, hourly_gamma=.99, **kwargs):
        if type(decision_hours) is not int or decision_hours not in INTERVALS:
            raise ValueError("Unsupported decision interval")
        if not 0 < hourly_gamma <= 1:
            raise ValueError("Hourly gamma must be in (0, 1]")
        self.decision_hours = decision_hours
        self.hourly_gamma = hourly_gamma
        super().__init__(candles, processor, **kwargs)

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Invalid decision action")
        hourly, rewards = [], []
        for offset in range(self.decision_hours):
            _, reward, terminated, truncated, info = super().step(action if offset == 0 else HOLD)
            hourly.append(info)
            rewards.append(reward * self.hourly_gamma ** offset)
            if terminated or truncated:
                break
        totals = {
            key: sum(row[key] for row in hourly)
            for key in ("base_return_reward", "executed_turnover", "turnover_penalty",
                        "drawdown_increase", "drawdown_penalty", "shaped_reward",
                        "step_fee", "step_slippage", "executed_notional")
            if key in info
        }
        self.previous_action = int(action)
        if "pre_trade_equity" in info:
            totals["pre_trade_equity"] = hourly[0]["pre_trade_equity"]
        return self._observation(), math.fsum(rewards), terminated, truncated, {
            **info, **totals, "trade": hourly[0]["trade"],
            "action": int(action), "market_hours": len(hourly), "hourly": hourly,
        }

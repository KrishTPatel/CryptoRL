"""Auditable portfolio reward components. Amounts and allocation fractions use float64."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PortfolioReward:
    lambda_turnover: float = 0.0
    lambda_drawdown: float = 0.0

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0
               for value in (self.lambda_turnover, self.lambda_drawdown)):
            raise ValueError("Reward coefficients must be finite and nonnegative")

    def calculate(self, previous_equity, new_equity, pre_trade_equity,
                  executed_notional, previous_drawdown, new_drawdown):
        if (not all(map(math.isfinite, (previous_equity, new_equity, pre_trade_equity,
                                       executed_notional, previous_drawdown, new_drawdown)))
                or min(previous_equity, new_equity, pre_trade_equity) <= 0
                or executed_notional < 0):
            raise ValueError("Invalid inputs for portfolio reward")
        base = 100.0 * (math.log(new_equity) - math.log(previous_equity))
        turnover = executed_notional / pre_trade_equity
        increase = max(0.0, new_drawdown - previous_drawdown)
        turnover_penalty = self.lambda_turnover * turnover
        drawdown_penalty = self.lambda_drawdown * increase
        total = base - turnover_penalty - drawdown_penalty
        if not all(map(math.isfinite, (turnover, turnover_penalty, drawdown_penalty, total))):
            raise ValueError("Non-finite reward result")
        return {
            "base_return_reward": base, "executed_turnover": turnover,
            "turnover_penalty": turnover_penalty, "drawdown_increase": increase,
            "drawdown_penalty": drawdown_penalty, "shaped_reward": total,
        }

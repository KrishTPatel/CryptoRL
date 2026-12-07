"""Reward-only additions to V1 portfolio execution."""

from dataclasses import dataclass

from portfoliorl.v2.features import ObservationEnv


@dataclass(frozen=True)
class Reward:
    turnover: float
    drawdown: float = 0.
    downside: float = 0.
    second_moment: float = 0.

    def penalties(self, base):
        return self.downside*max(0.,-base), self.second_moment*base**2


class RewardEnv(ObservationEnv):
    def __init__(self, frame, features, norm, *, terms, **kwargs):
        super().__init__(frame,features,norm,groups=(),reward=(terms.turnover,terms.drawdown),**kwargs)
        self.terms = terms

    def rebalance(self, target, intensity, action=None):
        obs,reward,fail,done,info = super().rebalance(target,intensity,action)
        downside,second = self.terms.penalties(info["base"])
        reward -= downside+second
        info.update(downside_penalty=float(downside),second_moment_penalty=float(second),reward=float(reward))
        return obs,float(reward),fail,done,info

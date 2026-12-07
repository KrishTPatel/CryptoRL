"""Pre-registered walk-forward research partition and promotion policy."""

from dataclasses import dataclass

import pandas as pd

from cryptorl.etf.data import DEFAULT, load
from cryptorl.etf.experiment import PPO_OPTIONS

FOLDS = (("2015-16","2015-01-01","2017-01-01"),
         ("2017-18","2017-01-01","2019-01-01"),
         ("2019-21","2019-01-01","2022-01-01"))
REWARD = (0.1152814100828903,0.)
SEEDS = (42,123,456)
CHECKPOINTS = (25000,50000)
EPISODE = 252
ARCH = {"pi":[64,64],"vf":[64,64]}
PROMOTION = {
    "min_sharpe_gain":.10, "min_positive_fold_and_seed_averages":2,
    "momentum_max_sharpe_shortfall":.10,"momentum_max_cagr_shortfall":.02,
    "max_drawdown":.35,"max_mean_drawdown_excess":.05,
    "min_double_cost_sharpe_gain":.05,"min_standard_cagr_gain":0.,
}


@dataclass(frozen=True)
class Fold:
    name: str
    train: pd.DataFrame
    history: pd.DataFrame
    evaluation: pd.DatetimeIndex

    def spec(self):
        return {"id":self.name,"train_first":str(self.train.index[0].date()),
                "train_last":str(self.train.index[-1].date()),"train_sessions":len(self.train),
                "eval_first":str(self.evaluation[0].date()),"eval_last":str(self.evaluation[-1].date()),
                "eval_sessions":len(self.evaluation)}


def folds():
    # This function has no loader for either reserved or previously inspected slices.
    data = pd.concat([load(DEFAULT,"train"),load(DEFAULT,"development")])
    for name,start,end in FOLDS:
        train = data.loc[data.index<start]
        evaluation = data.index[(data.index>=start)&(data.index<end)]
        history = data.loc[data.index<end]
        yield Fold(name,train,history,evaluation)

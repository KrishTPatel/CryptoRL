"""Training-only episode interventions on original portfolio accounting."""
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from cryptorl.etf.env import INITIAL, STANDARD
from portfoliorl.v2.features import ObservationEnv
from portfoliorl.v2.protocol import REWARD


@dataclass(frozen=True)
class Design:
    lengths: tuple = (252,)
    initial: str = "cash"
    regime_strength: float = 0.
    costs: tuple = (1., 1.)
    history: str = "original"
    synthetic: float = 0.
    block: int = 60
    auxiliary: str = ""


GRID = {
    "Control": Design(), "Extended": Design(history="expanded"),
    "Episode63": Design(lengths=(63,)), "Episode126": Design(lengths=(126,)),
    "Episode504": Design(lengths=(504,)), "EpisodeMixed": Design(lengths=(63,126,252,504)),
    "InitialTemplates": Design(initial="templates"), "InitialDirichlet": Design(initial="dirichlet"),
    "RegimeModerate": Design(regime_strength=.5), "RegimeBalanced": Design(regime_strength=1.),
    "CostsModerate": Design(costs=(.75,1.25)), "CostsWide": Design(costs=(.5,1.5)),
    "Bootstrap20-25": Design(synthetic=.25,block=20), "Bootstrap60-25": Design(synthetic=.25),
    "Bootstrap126-25": Design(synthetic=.25,block=126), "Bootstrap60-50": Design(synthetic=.50),
    "AuxMixed": Design(auxiliary="mixed"), "AuxPretrain": Design(auxiliary="pretrain"),
    "AuxMixedFinal": Design(auxiliary="mixed-final"),
}
TEMPLATES = np.array([[0,0,0,0,1],[.25,.25,.25,.25,0],[.55,.25,.08,.07,.05],
                      [.10,.05,.65,.10,.10],[.25,.20,.25,.15,.15]])
REGIMES = ("joint weakness","defensive lead","equity down","equity up high vol",
           "equity up low vol","equity bond divergence")


def regimes(frame):
    close = frame.xs("close",axis=1,level=1)
    r = close.pct_change(20)
    equity = r.iloc[:,:2].mean(axis=1)
    vol = close.iloc[:,:2].pct_change().mean(axis=1).rolling(20).std()
    expanding_median = vol.expanding(min_periods=20).median()
    down, bond_down = equity < 0, r.iloc[:,2] < 0
    return np.select([down & bond_down, down & (r.iloc[:,3] > .03), down,
                      bond_down, vol > expanding_median], [0,1,2,5,3],default=4)


def start_weights(labels, strength):
    counts = np.bincount(labels,minlength=len(REGIMES))
    # Clip inverse-frequency weighting before mixing with uniform sampling.
    balanced = np.clip(len(labels)/(max(1,np.count_nonzero(counts))*counts[labels]),.4,3.)
    return (1-strength)/len(labels) + strength*balanced/balanced.sum()


class DiversityEnv(ObservationEnv):
    def __init__(self, sources, norm, design):
        frame, features = sources["original"]
        super().__init__(frame,features,norm,groups=(),episode=max(design.lengths),reward=REWARD)
        self.design = design
        self.paths = {}
        columns = [list(key) for key in frame.columns.get_level_values(0).unique()]
        for key,(item,values) in sources.items():
            if not values.index.equals(item.index) or [list(col) for col in values.columns]!=norm["columns"]:
                raise ValueError("Training path feature identity changed")
            matrix = ((values.to_numpy()-norm["mean"])/norm["scale"]).astype(np.float32)
            if not np.isfinite(matrix[self.start:]).all() or len(item)<=self.start+max(design.lengths):
                raise ValueError(f"{key} missing eligible training observations")
            self.paths[key] = (item.index,item.xs("open",axis=1,level=1).to_numpy(),
                               item.xs("close",axis=1,level=1).to_numpy(),matrix,regimes(item))
        self.synthetic = tuple(key for key in sources if key.startswith("synthetic"))
        self.path = "original"
        self.decisions = 0
        self.current = {}
        self.episodes = []
        self.sampling = {}
        if design.regime_strength:
            for key, (dates, _, _, _, labels) in self.paths.items():
                for length in design.lengths:
                    self.sampling[key,length] = start_weights(labels[self.start:len(dates)-length],design.regime_strength)

    def activate(self, key):
        self.path = key
        self.dates,self.opens,self.closes,self.base_market,self.labels = self.paths[key]
        self.market = self.base_market
        self.extra_market = self.base_market[:, :0]

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self,seed=seed)
        rng = self.np_random
        key = "original"
        if self.design.synthetic and rng.random()<self.design.synthetic:
            key = self.synthetic[int(rng.integers(len(self.synthetic)))]
        if self.design.auxiliary:
            mode = self.design.auxiliary
            if (mode == "pretrain" and self.decisions < 25600 or
                mode == "mixed" and rng.random()<.5 or
                mode == "mixed-final" and self.decisions < 74752 and rng.random()<.5):
                key = "auxiliary"
        self.activate(key)
        lengths = self.design.lengths
        self.episode = lengths[int(rng.integers(len(lengths)))] if len(lengths)>1 else lengths[0]
        probabilities = self.sampling.get((key,self.episode))
        high = len(self.dates)-self.episode
        self.i = int(rng.integers(self.start,high) if probabilities is None else
                     rng.choice(high-self.start,p=probabilities)+self.start)
        self.last = self.i+self.episode
        low,high_cost = self.design.costs
        cost = float(rng.uniform(low,high_cost)) if low!=high_cost else low
        self.fee,self.slip = (rate*cost for rate in STANDARD)
        weights = TEMPLATES[0]
        if self.design.initial=="templates":
            weights = TEMPLATES[int(rng.integers(len(TEMPLATES)))]
        if self.design.initial=="dirichlet":
            weights = rng.dirichlet(np.full(5,1.5))
        self.equity = self.peak = INITIAL
        self.cash = INITIAL*weights[-1]
        self.basis = INITIAL*weights[:-1]
        self.shares = self.basis/self.closes[self.i]
        self.drawdown = self.recent_turnover = self.recent_cost = 0.
        self.age = 0
        self.mark_history.clear()
        self.mark_history.append(INITIAL)
        self.current = {"path":key,"first":str(self.dates[self.i].date()),"length":self.episode,
                        "start_at_decision":self.decisions,"cost":cost,"weights":weights.tolist(),
                        "regime":REGIMES[self.labels[self.i]]}
        self.episodes.append(self.current)
        return self.observation(), {}

    def step(self, action):
        result = super().step(action)
        self.decisions += 1
        result[-1].update(training_path=self.path,training_regime=REGIMES[self.labels[self.i-1]])
        return result

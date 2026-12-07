"""Causal feature groups layered over the exact frozen V1 schema."""

from collections import deque
from itertools import combinations

import gymnasium as gym
import numpy as np
import pandas as pd

from cryptorl.etf.env import INITIAL, PortfolioEnv, market_features

WARMUP = 252
GROUPS = {
    "Control": (), "M": ("M",), "R": ("R",), "G": ("G",), "P": ("P",),
    "All": ("M", "R", "G", "P"),
}
PORTFOLIO = ("hhi", "net5_log", "net_vol20", "unrealized_by_asset", "risk_weight_above_sma200")


def market(frame, groups):
    base = market_features(frame)
    close = frame.xs("close", axis=1, level=1)
    returns = close.pct_change(fill_method=None)
    frames = [base]
    extra = {}

    def add(group, field, values):
        if isinstance(values, pd.DataFrame):
            for symbol in values:
                extra[group, f"{symbol}.{field}"] = values[symbol]
        else:
            extra[group, field] = values

    if "M" in groups:
        add("M","return120",close.pct_change(120,fill_method=None))
        add("M","return252",close.pct_change(252,fill_method=None))
        add("M","distance_sma200",close/close.rolling(200).mean()-1)
        # Compare two disjoint 20-session return windows.
        add("M","acceleration20",np.log(close).diff(20).diff(20))
    if "R" in groups:
        ret60 = close.pct_change(60,fill_method=None)
        rank = (ret60.rank(axis=1,method="average")-1)/(len(close.columns)-1)
        add("R","rank60",rank-.5)
        vol60 = returns.rolling(60).std(ddof=0)
        relative = ret60 / vol60.clip(lower=1e-8) / np.sqrt(60)
        add("R","relative_risk_adjusted60",relative.sub(relative.mean(axis=1),axis=0))
        add("R","dispersion20",close.pct_change(20,fill_method=None).std(axis=1,ddof=0))
    if "G" in groups:
        add("G","vol10_to_60",returns.rolling(10).std(ddof=0)/returns.rolling(60).std(ddof=0).clip(lower=1e-8))
        add("G","drawdown60",close/close.rolling(60).max()-1)
        negative = returns.clip(upper=0)
        add("G","downside_share20",np.sqrt(negative.pow(2).rolling(20).mean()/
            returns.pow(2).rolling(20).mean().clip(lower=1e-16)))
        correlations = [returns[left].rolling(60).corr(returns[right]) for left,right in combinations(close,2)]
        add("G","mean_pair_correlation60",pd.concat(correlations,axis=1).mean(axis=1,skipna=False))
        if "SPY" in returns and "TLT" in returns:
            pair = returns.SPY
            add("G","SPY_TLT_correlation_shift",pair.rolling(20).corr(returns.TLT)-pair.rolling(60).corr(returns.TLT))
        above = close.gt(close.rolling(50).mean()).mean(axis=1)
        add("G","breadth_above_sma50",above.where(close.rolling(50).mean().notna().all(axis=1)))
    if extra:
        frames.append(pd.DataFrame(extra,index=frame.index))
    return pd.concat(frames,axis=1).replace([np.inf,-np.inf],np.nan)


def fit_market(features):
    clean = features.iloc[WARMUP:].dropna()
    if len(clean) != len(features)-WARMUP or clean.empty:
        raise ValueError("Missing V2 features after common warm-up")
    return {"columns":[list(key) for key in clean.columns],
            "mean":clean.mean().tolist(),"scale":clean.std(ddof=0).clip(lower=1e-8).tolist(),
            "sessions":len(clean),"fit_from":str(clean.index[0].date()),"fit_through":str(clean.index[-1].date())}


def portfolio_values(weights, equity, asset_values, basis, trailing_marks, above200):
    log_marks = np.log(trailing_marks)
    trailing = np.diff(log_marks)
    growth = log_marks[-1]-log_marks[-6] if len(log_marks)>=6 else 0.
    vol = trailing.std() if len(trailing)>=2 else 0.
    return np.r_[weights@weights,growth,vol,(asset_values-basis)/equity,weights[:-1]@above200]


class ObservationEnv(PortfolioEnv):
    """Shares V1 execution, reward and action semantics."""

    def __init__(self, frame, features, norm, *, groups, start=None, episode=None, cost=1, reward=(0.,0.),
                 portfolio_center=None, neutralize=None):
        width = 10*len(frame.columns.get_level_values(0).unique())
        base_norm = {field:norm[field][:width] for field in ("mean","scale","columns")}
        super().__init__(frame,base_norm,start=start,episode=episode,cost=cost,reward=reward)
        if [list(key) for key in features.columns] != norm["columns"] or not features.index.equals(frame.index):
            raise ValueError("V2 feature order or market dates changed")
        matrix = ((features.to_numpy()-norm["mean"])/norm["scale"]).astype(np.float32)
        if not np.isfinite(matrix[WARMUP:]).all():
            raise ValueError("Invalid V2 feature values after common warm-up")
        self.start = max(self.start,WARMUP) if start is None else self.start
        if self.start<WARMUP or (episode is not None and self.start+episode>=len(frame)):
            raise ValueError("Insufficient shared V2 warm-up or episode coverage")
        self.base_market = matrix[:,:width]
        self.extra_market = matrix[:,width:]
        self.portfolio_group = "P" in groups
        self.portfolio_center = portfolio_center
        self.neutralize = neutralize
        self.extra_groups = np.array(features.columns[width:].get_level_values(0))
        self.above200 = (frame.xs("close",axis=1,level=1) >
                         frame.xs("close",axis=1,level=1).rolling(200).mean()).to_numpy()
        self.mark_history = deque(maxlen=20)
        size = self.observation_space.shape[0]+self.extra_market.shape[1]+(
            len(self.symbols)+4 if self.portfolio_group else 0)
        self.observation_space = gym.spaces.Box(-np.inf,np.inf,(size,),np.float32)

    def reset(self, **kwargs):
        self.mark_history.clear()
        self.mark_history.append(INITIAL)
        return super().reset(**kwargs)

    def portfolio(self):
        values = self.shares*self.closes[self.i]
        weights = np.r_[values,self.cash]/self.equity
        return portfolio_values(weights,self.equity,values,self.basis,self.mark_history,self.above200[self.i])

    def observation(self):
        # Keep all original features in their original positions.
        base = super().observation()
        base[:self.base_market.shape[1]] = self.base_market[self.i]
        extra = self.extra_market[self.i]
        if self.neutralize is not None:
            extra = np.where(self.extra_groups==self.neutralize,0.,extra)
        if self.portfolio_group:
            values = self.portfolio()
            if self.portfolio_center is not None:
                values = (values-self.portfolio_center["mean"])/self.portfolio_center["scale"]
            if self.neutralize=="P":
                values = np.zeros_like(values)
            return np.r_[base,extra,values].astype(np.float32)
        return np.r_[base,extra].astype(np.float32)

    def rebalance(self, target, intensity, action=None):
        result = super().rebalance(target,intensity,action)
        if not self.portfolio_group:
            return result
        self.mark_history.append(self.equity)
        return self.observation(),*result[1:]

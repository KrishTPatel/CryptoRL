"""Causal composition of frozen policies on one authoritative portfolio."""
from dataclasses import dataclass
from itertools import groupby
import numpy as np

from cryptorl.etf.env import project
from cryptorl.etf.evaluate import metrics


@dataclass(frozen=True)
class Config:
    families: tuple
    weights: tuple
    method: str = "mean"


def proposals(actions):
    raw = np.asarray(actions,dtype=np.float64)
    if raw.ndim!=2 or raw.shape[1]!=6 or not np.isfinite(raw).all():
        raise ValueError("Invalid member action")
    bounded = raw.clip(-1,1)
    return np.stack([project(row) for row in bounded[:,:-1]]),bounded[:,-1].clip(min=0)


def normalize(weights):
    w = np.asarray(weights,dtype=np.float64)
    if w.ndim!=1 or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:
        raise ValueError("Invalid ensemble weights")
    return w/w.sum()


def combine(current,targets,intensity,weights,method="mean"):
    w = normalize(weights)
    i = np.asarray(intensity,dtype=np.float64)
    if len(w)!=len(i) or np.shape(targets)!=(len(i),len(current)):
        raise ValueError("Ensemble proposal shape differs")
    if not np.isfinite(targets).all() or not np.isfinite(i).all() or (i<0).any() or (i>1).any():
        raise ValueError("Invalid economic proposals")
    if (targets<0).any() or not np.allclose(targets.sum(axis=1),1,rtol=0,atol=1e-12):
        raise ValueError("Invalid target simplex")
    delta = i[:,None]*(targets-current)
    desired = current+delta
    strength = float(w@i)
    disagreement = float(w@np.abs(delta).sum(axis=1))
    net = np.abs(w@delta).sum()
    consensus = float(min(1.,net/disagreement)) if disagreement else 0.
    if strength==0.:
        return current.copy(),0.,desired,consensus
    if method=="median":
        positive = w>0
        strength = float(i[positive].max())
        result = project(np.median(desired[positive],axis=0))
        change = result-current
        if np.abs(change).sum()<=1e-12:
            return current.copy(),0.,desired,consensus
        target = project(current+change/strength)
    else:
        target = (w*i)@targets/strength
        if method=="consensus":
            strength *= consensus
        elif method!="mean":
            raise ValueError("Unknown ensemble method")
    if strength==0:
        return current.copy(),0.,desired,consensus
    return target,strength,desired,consensus


def causal_weights(base,history):
    """Use up to 63 already-settled daily family shadow returns."""
    base = normalize(base)
    if len(history)<21:
        return base
    recent = np.asarray(history[-63:])
    score = np.clip(recent.mean(axis=0)/np.maximum(recent.std(axis=0),.002),-.5,.5)
    tilted = normalize(base*np.exp(score))
    return .5*base+.5*tilted


def measures(rows,symbols):
    result = metrics(rows,symbols)
    holds = np.array([r["intensity"]==0 for r in rows])
    fills = np.array([bool(r["trades"]) for r in rows])
    result.update(concentration=float(np.square([r["weights"] for r in rows]).sum(axis=1).mean()),
                  zero_intensity_fraction=float(holds.mean()),no_fill_fraction=float((~fills).mean()),
                  longest_hold=max((len(list(g)) for key,g in groupby(holds) if key),default=0),
                  consecutive_rebalances=float((fills[1:]&fills[:-1]).mean()) if len(fills)>1 else 0.,
                  intensity_quantiles=np.quantile([r["intensity"] for r in rows],[.1,.5,.9]).tolist())
    return result


def rollout(env,config,members,shadow_envs=None):
    """Members receive shared close state, shadow returns settle only after deciding."""
    groups = [members[family] for family in config.families]
    keys = [key for group in groups for key,_ in group]
    actors = [predict for group in groups for _,predict in group]
    sizes = [len(group) for group in groups]
    cuts = np.cumsum([0,*sizes])
    shadows = [shadow_envs[key] for key in keys] if shadow_envs else []
    if shadows:
        for shadow in shadows:
            shadow.reset()
    obs,_ = env.reset()
    trace,performance = [],[]
    for _ in range(env.last-env.i):
        raw = np.stack([predict(obs) for predict in actors])
        targets,intensity = proposals(raw)
        # Keep exact close holdings for proposal diagnostics and robust aggregation.
        w = np.r_[env.shares*env.closes[env.i],env.cash]/env.equity
        weights = causal_weights(config.weights,performance) if shadows else normalize(config.weights)
        expanded = np.repeat(weights/np.asarray(sizes),sizes)
        target,amount,desired,agreement = combine(w,targets,intensity,expanded,config.method)
        closing = env.equity
        obs,_,_,_,event = env.rebalance(target,amount)
        event.update(member_keys=keys,member_actions=raw.tolist(),member_intensity=intensity.tolist(),
                     member_target=targets.tolist(),member_desired=desired.tolist(),decision_weights=w.tolist(),
                     ensemble_decision_desired=(w+amount*(target-w)).tolist(),
                     family_weights=weights.tolist(),consensus=agreement,equity_before_decision=closing)
        trace.append(event)
        if shadows:
            returns = []
            for actor,shadow in zip(actors,shadows):
                initial = shadow.equity
                shadow.step(actor(shadow.observation()))
                returns.append(shadow.equity/initial-1)
            performance.append([float(np.mean(returns[a:b])) for a,b in zip(cuts,cuts[1:])])
    return {"metrics":measures(trace,env.symbols),"replay":trace}

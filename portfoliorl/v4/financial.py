"""Financial diagnostics computed from recorded development trajectories."""

import gzip
import json
from collections import defaultdict

import numpy as np

from cryptorl.etf.env import PortfolioEnv
from cryptorl.etf.evaluate import metrics, replay
from portfoliorl.v2.features import ObservationEnv
from portfoliorl.v2.run import build, make_env
from portfoliorl.v3.report import regime_table
from portfoliorl.v4.training import MeasuredPPO, fold_map


def replay_rows(root,row,cost=1):
    folder=root/"runs"/row["name"]/f"seed{row['seed']}-{row['fold']}"
    with gzip.open(folder/f"{row['budget']}-cost{cost}.json.gz","rt") as stream:
        return json.load(stream)["replay"]


def exposure_target(relative, target, *, tolerance=1e-10):
    """Match average marked weights via a static buy-and-hold position."""
    target=np.asarray(target,dtype=float)
    weights=target.copy()
    support=target>0
    if not len(relative) or not support.any():
        raise ValueError("Exposure diagnostic needs prices and market weights")
    for _ in range(200):
        each=relative*weights
        actual=(each/each.sum(axis=1,keepdims=True)).mean(axis=0)
        if np.max(np.abs(actual-target))<tolerance:
            return weights
        weights[support] *= target[support]/actual[support]
        weights/=weights.sum()
    raise ValueError("Could not solve matched buy-and-hold weights")


def matched(env,steps):
    target=np.mean([row["weights"] for row in steps],axis=0)
    env.reset()
    first=env.i+1
    relative=np.column_stack((env.closes[first:env.last+1]/env.opens[first],np.ones(env.last-env.i)))
    wanted=exposure_target(relative,target)
    # Invert the execution cost so the resulting open weights match the solution.
    drag=(1+env.fee)*(1+env.slip)-1
    risky=wanted[:-1]/(1+drag*sum(wanted[:-1]))
    purchase=np.r_[risky,1-risky.sum()]
    rows=[]
    while env.i<env.last:
        _,_,_,_,info=env.rebalance(purchase,float(not rows))
        rows.append(info)
    actual=np.mean([step["weights"] for step in rows],axis=0)
    error=float(np.max(np.abs(actual-target)))
    if error>1e-8:
        raise ValueError("Matched static reference changed average exposure")
    return {"metrics":metrics(rows,env.symbols),"max_allocation_error":error}


def inspect_models(root,rows):
    import torch
    torch.set_num_threads(1)
    folds=fold_map()
    prepared={name:build(fold,"Control") for name,fold in folds.items()}
    results=[]
    for row in rows:
        fold=folds[row["fold"]]
        spec=prepared[row["fold"]]
        feature,norm,_=spec
        standard=replay_rows(root,row)
        env=make_env(fold,"Control",spec)
        exposure=matched(env,standard)
        train_env=ObservationEnv(fold.train,feature.loc[fold.train.index],norm,groups=())
        path=root/"runs"/row["name"]/f"seed{row['seed']}-{row['fold']}"/f"{row['budget']}.zip"
        model=MeasuredPPO.load(path,device="cpu")
        in_sample=replay(train_env,model=model)["metrics"]
        results.append({k:row[k] for k in ("name","seed","fold","budget")}|
                       {"matched_exposure":exposure,"in_sample":in_sample,
                        "regimes":regime_table(fold,standard)})
    return results

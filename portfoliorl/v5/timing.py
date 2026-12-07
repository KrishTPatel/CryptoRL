"""Replay controlled allocation schedules with identical market and cost accounting."""

import gzip
import json

import numpy as np

from cryptorl.etf.evaluate import metrics, replay
from portfoliorl.v2.run import build
from portfoliorl.v4.financial import matched
from portfoliorl.v4.training import MeasuredPPO
from portfoliorl.v5.track_b import dev_folds, wrapper

SHUFFLES=(117,371,812)
DELAYS=(1,5)


def rows_from(directory,row,cost=1):
    folder=directory/"runs"/row["name"]/f"seed{row['seed']}-{row['fold']}"
    with gzip.open(folder/f"{row['budget']}-cost{cost}.json.gz","rt") as stream:
        return folder,json.load(stream)


def prescribed(env,schedule):
    env.reset()
    rows=[]
    for target,intensity in schedule:
        _,_,_,_,info=env.rebalance(np.asarray(target,dtype=float),float(intensity))
        rows.append(info)
    if env.i!=env.last:
        raise ValueError("Timing replay did not cover the full evaluation")
    return rows


def buy_hold_schedule(target, length):
    return [(target,float(i==0)) for i in range(length)]


def risk_matched(env, actual):
    """Fit a constant risky-sleeve blend to realized policy volatility."""
    cash=np.r_[np.zeros(len(env.symbols)),1.]
    shares=np.array([actual["allocation"][s] for s in env.symbols])
    sleeves=shares.sum()
    if sleeves:
        risky=np.r_[shares/sleeves,0.]
    else:
        risky=np.r_[np.full(len(env.symbols),1/len(env.symbols)),0.]
    aim=actual["volatility"]

    env.reset()
    first=env.i+1
    relative=env.closes[first:env.last+1]/env.opens[first]
    weighted=relative@risky[:-1]
    markup=(1+env.fee)*(1+env.slip)

    def volatility(scale):
        invested=min(scale,1/markup)
        marks=np.r_[1., 1-invested*markup+invested*weighted]
        return np.sqrt(252)*np.std(marks[1:]/marks[:-1]-1)

    maximum=volatility(1.)
    if aim>=maximum:
        scale=1.
    elif aim<=1e-10:
        scale=0.
    else:
        low,high=0.,1.
        for _ in range(22):
            middle=(low+high)/2
            if volatility(middle)<aim:
                low=middle
            else:
                high=middle
        scale=(low+high)/2
    target=scale*risky+(1-scale)*cash
    result=metrics(prescribed(env,buy_hold_schedule(target,len(weighted))),env.symbols)
    if abs(result["volatility"]-volatility(scale))>1e-9:
        raise ValueError("Risk matching disagrees with realized execution accounting")
    return {"metrics":result,"risk_residual":float(result["volatility"]-aim),"reachable":bool(aim<=maximum+1e-6)}


def periodic_matched(env,actual):
    weights=np.array([actual["allocation"][key] for key in (*env.symbols,"USD")])
    support=weights>0
    target=weights.copy()
    env.reset()
    opening=env.dates[env.i+1:]
    days=[i==0 or opening[i].month!=opening[i-1].month for i in range(len(opening))]
    for _ in range(7):
        rows=prescribed(env,[(target,rebal) for rebal in days])
        actual_weights=np.mean([row["weights"] for row in rows],axis=0)
        error=float(np.max(np.abs(actual_weights-weights)))
        if error<1e-6:
            break
        target[support] *= weights[support]/actual_weights[support]
        target/=target.sum()
    return {"metrics":metrics(rows,env.symbols),"max_allocation_error":error}


def diagnostics(directory,row,*,full=True):
    folder,result=rows_from(directory,row)
    fold=dev_folds()[row["fold"]]
    spec=build(fold,"Control")
    env=wrapper(fold,spec,"Control")
    values=result["replay"]
    original=[(record["target"],record["intensity"]) for record in values]
    replayed=prescribed(env,original)
    np.testing.assert_allclose([item["equity"] for item in replayed],[item["equity"] for item in values],rtol=0,atol=1e-8)
    actual=result["metrics"]
    output={"static exposure matched":matched(env,values)}
    if full:
        output["monthly exposure matched"]=periodic_matched(env,actual)
        output["static risk matched"]=risk_matched(env,actual)
        for lag in DELAYS:
            neutral=[0.]*len(env.symbols)+[1.]
            schedule=[(neutral,0.)]*lag+original[:-lag]
            output[f"delay {lag}"]={"metrics":metrics(prescribed(env,schedule),env.symbols)}
        for seed in SHUFFLES:
            slots=np.random.default_rng(seed).permutation(len(original))
            shuffled=[original[i] for i in slots]
            output[f"shuffle {seed}"]={"metrics":metrics(prescribed(env,shuffled),env.symbols)}
    feature,norm,_=spec
    from portfoliorl.v5.actions import ActionEnv
    train=ActionEnv(fold.train,feature.loc[fold.train.index],norm,name=row["name"])
    actor=MeasuredPPO.load(folder/f"{row['budget']}.zip",device="cpu")
    in_sample=replay(train,model=actor)["metrics"]
    from portfoliorl.v3.report import regime_table
    return {**{key:row[key] for key in ("name","seed","fold","budget")},
            "actual":actual,"comparators":output,"in_sample":in_sample,"regimes":regime_table(fold,values)}

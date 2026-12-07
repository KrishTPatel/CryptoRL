"""Measure memory interventions and allocation timing without touching reserves."""

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter,process_time

import numpy as np
import torch

from cryptorl.etf.data import write
from cryptorl.etf.evaluate import metrics
from portfoliorl.v2.features import ObservationEnv
from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import build,make_env
from portfoliorl.v4.financial import matched
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import MeasuredPPO
from portfoliorl.v5.timing import DELAYS,SHUFFLES,periodic_matched,prescribed,risk_matched,rows_from
from portfoliorl.v5.track_b import dev_folds
from portfoliorl.v6.study import OUTPUT,MID,read
from portfoliorl.v6.training import LONG,MeasuredRecurrent,replay_policy

RESET=(1,5,20)


def job(args):
    cpu=process_time()
    output,row,do_timing,do_memory=args
    torch.set_num_threads(1)
    fold=dev_folds()[row["fold"]]
    spec=build(fold,"Control")
    recurrent=row["name"].startswith("LSTM")
    directory=V4 if row.get("source")=="v4" else output
    folder,data=rows_from(directory,row)
    model=(MeasuredRecurrent if recurrent else MeasuredPPO).load(folder/f"{row['budget']}.zip",device="cpu")
    steps=data["replay"]
    original=[(step["target"],step["intensity"]) for step in steps]
    env=make_env(fold,"Control",spec)
    symbol_order=env.symbols
    train_features,norm,_=spec
    train=ObservationEnv(fold.train,train_features.loc[fold.train.index],norm,groups=())
    in_sample=replay_policy(train,model)["metrics"]
    result={key:row[key] for key in ("name","fold","seed","budget")}
    result.update(in_sample=in_sample,original=data["metrics"])
    if do_memory:
        memory=[]
        actual=np.asarray([step["action"] for step in steps])
        for days in RESET:
            replay=replay_policy(env,model,reset_interval=days)
            actions=np.asarray([step["action"] for step in replay["replay"]])
            memory.append({"days":days,"scores":replay["metrics"],
                           "action_l1_mean":float(np.abs(actions-actual).sum(axis=1).mean()),
                           "sign_gate_flip":float(np.mean((actions[:,-1]<=0)!=(actual[:,-1]<=0)))})
        result["memory"]=memory
        obs,_=env.reset()
        state=None
        same=[]
        for j,step in enumerate(steps):
            action,state=model.predict(obs,state=state,episode_start=np.array([j==0]),deterministic=True)
            reset,_=model.predict(obs,state=None,episode_start=np.array([True]),deterministic=True)
            np.testing.assert_allclose(action,step["action"],rtol=0,atol=2e-6)
            same.append((float(np.abs(action-reset).sum()),
                         float((action[-1]<=0)!=(reset[-1]<=0))))
            obs,_,_,_,_=env.step(step["action"])
        result["same_state_daily_reset"]={"action_l1_mean":float(np.mean([item[0] for item in same])),
                                          "exact_hold_flip":float(np.mean([item[1] for item in same]))}
    if do_timing:
        check=prescribed(env,original)
        np.testing.assert_allclose([step["equity"] for step in check],[step["equity"] for step in steps],rtol=0,atol=1e-8)
        fitted={"static exposure":matched(env,steps),"monthly exposure":periodic_matched(env,data["metrics"]),
                "static risk matched":risk_matched(env,data["metrics"])}
        for lag in DELAYS:
            cash=[0.]*len(symbol_order)+[1.]
            shifted=prescribed(env,[(cash,0.)]*lag+original[:-lag])
            fitted[f"delay {lag}"]={"metrics":metrics(shifted,symbol_order)}
        for seed in SHUFFLES:
            shuffled=np.random.default_rng(seed).permutation(len(original))
            values=prescribed(env,[original[i] for i in shuffled])
            fitted[f"shuffle {seed}"]={"metrics":metrics(values,symbol_order)}
        result["timing"]=fitted
    result["cpu_seconds"]=process_time()-cpu
    return result


def main(output=OUTPUT,workers=6):
    start=perf_counter()
    candidates=read(output/"selection.json")
    rows=read(output/"results.json")["rows"]
    regularization=read(output/"regularization-plan.json")
    parent_names=set(regularization)|{row["parent"] for row in regularization.values()}
    elected=set(candidates["confirmed"])
    all_jobs=[]
    for row in rows:
        name,fold,seed,budget=(row[key] for key in ("name","fold","seed","budget"))
        primary=seed in SEEDS and fold!="2013-14"
        timing=(primary and name in {"Control",*elected} and
                (budget==MID or (budget==LONG and (name=="Control" or name in candidates["extended"]))))
        memory=primary and name.startswith("LSTM") and (budget==MID or name in elected and budget==LONG)
        generalization=timing or memory or (primary and budget==MID and seed==42 and name in parent_names)
        if generalization:
            all_jobs.append((output,row,timing,memory))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        answers=list(pool.map(job,all_jobs))
    write(output/"diagnostics.json",answers)
    write(output/"diagnostic-runtime.json",{"wall_seconds":perf_counter()-start,
                                           "cpu_seconds":sum(row["cpu_seconds"] for row in answers)})
    print("Analyzed",len(answers),"trajectories",flush=True)


if __name__=="__main__":
    main()

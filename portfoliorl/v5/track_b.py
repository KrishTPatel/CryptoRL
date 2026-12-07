"""Screen and confirm action-only V5 variants."""

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
import gzip
import json
import resource
from pathlib import Path
from shutil import copy2
from time import monotonic

import numpy as np
import pandas as pd
import torch

from cryptorl.etf.data import DEFAULT,load,write
from cryptorl.etf.evaluate import replay
from portfoliorl.v2.protocol import ARCH,EPISODE,FOLDS,Fold,PROMOTION,REWARD,SEEDS
from portfoliorl.v2.run import OUTPUT as V2,build
from portfoliorl.v4.search import EARLY,EXTRA_SEEDS,agg,gate,selected_rows
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import Capture,MeasuredPPO,SCREEN,Settings,fold_map,resume
from portfoliorl.v5.actions import ActionEnv,GatePolicy,NAMES
from portfoliorl.v5.track_a import ROOT_OUT,read

OUT=ROOT_OUT/"track-b"
REGULAR=tuple(name for name,_,_ in FOLDS)
STRESS="2013-14"
LATER=(250880,500224)


def dev_folds():
    result=fold_map()
    history=load(DEFAULT,"train").loc[:"2014-12-31"]
    train=history.loc[:"2012-12-31"]
    result[STRESS]=Fold(STRESS,train,history,history.index[history.index>train.index[-1]])
    return result


def wrapper(fold,spec,name,*,train=False,cost=1):
    features,norm,_=spec
    values={"name":name,"cost":cost,"reward":REWARD}
    if train:
        return ActionEnv(fold.train,features.loc[fold.train.index],norm,episode=EPISODE,**values)
    return ActionEnv(fold.history,features,norm,start=fold.evaluation[0],**values)


class ActionCapture(Capture):
    def _on_rollout_end(self):
        buf=self.model.rollout_buffer
        raw=buf.actions.reshape(-1,buf.actions.shape[-1])
        self.previous={"decisions":self.num_timesteps,"advantage":np.quantile(buf.advantages,[.1,.5,.9]).tolist(),
                       "reward":np.quantile(buf.rewards,[.1,.5,.9]).tolist(),
                       "raw_action_quantiles":np.quantile(raw,[.1,.5,.9],axis=0).tolist()}


def evaluation(folder,label,fold,spec,name,model):
    scores={}
    for cost in (0,1,2):
        env=wrapper(fold,spec,name,cost=cost)
        result=replay(env,model=model)
        rows=result["replay"]
        if [r["date"] for r in rows]!=[str(i.date()) for i in fold.evaluation]:
            raise ValueError("Action replay calendar mismatch")
        weights=np.asarray([r["weights"] for r in rows])
        intensities=np.asarray([r["intensity"] for r in rows])
        executed=np.asarray([bool(r["trades"]) for r in rows])
        result["metrics"].update(concentration=float(np.square(weights).sum(axis=1).mean()),
             zero_intensity_fraction=float((intensities==0).mean()), full_intensity_fraction=float((intensities==1).mean()),
             attempted_without_fill=int(((intensities>0)&~executed).sum()),
             intensity_quantiles=np.quantile(intensities,[.1,.5,.9]).tolist())
        with gzip.open(folder/f"{label}-cost{cost}.json.gz","wt",compresslevel=2) as stream:
            json.dump(result,stream,allow_nan=False,separators=(",",":"))
        scores[str(cost)]=result["metrics"]
    return scores


def execute(task):
    torch.set_num_threads(1)
    output,name,seed,fold_name,budgets=task
    folder=Path(output)/"runs"/name/f"seed{seed}-{fold_name}"
    folder.mkdir(parents=True,exist_ok=True)
    fold=dev_folds()[fold_name]
    spec=build(fold,"Control")
    env=wrapper(fold,spec,name,train=True)
    existing=max((int(p.stem) for p in folder.glob("*.state") if p.with_suffix(".json").exists()
                  and int(p.stem)<=max(budgets)),default=0)
    if existing<max(budgets):
        if existing:
            model=resume(folder/str(existing),env)
            visits=read(folder/f"{existing}.json")["session_visits"]
        else:
            model=MeasuredPPO(GatePolicy if name=="Gate" else "MlpPolicy",env,seed=seed,device="cpu",
                              policy_kwargs={"net_arch":ARCH},**Settings().options())
            visits={}
        model.learn(max(budgets)-existing,reset_num_timesteps=False,
                    callback=ActionCapture(budgets,folder,visits))
    rows=[]
    for budget in budgets:
        path=folder/f"financial-{budget}.json"
        if not path.exists():
            model=MeasuredPPO.load(folder/f"{budget}.zip",device="cpu")
            values=evaluation(folder,str(budget),fold,spec,name,model)
            write(path,{"scores":values,"parameters":sum(p.numel() for p in model.policy.parameters())})
        rows.append({"name":name,"fold":fold_name,"seed":seed,"budget":budget,
                     "training":read(folder/f"{budget}.json"),**read(path)})
    return rows


def all_folds(rows,name,budget,seeds=SEEDS):
    return selected_rows(rows,name,budget,REGULAR,seeds)


def early(rows,name,budget,seeds=SEEDS):
    return selected_rows(rows,name,budget,EARLY,seeds)


def stable(group):
    return all(r["scores"]["1"]["allocation"]["USD"]<.995 and
               r["training"]["last_rollout"].get("approx_kl",0)<.075 for r in group)


def run(output,workers):
    start=monotonic()
    children_before=resource.getrusage(resource.RUSAGE_CHILDREN)
    output.mkdir(parents=True,exist_ok=True)
    design={"actions":list(NAMES),"incumbent":"Original V1 clip/simplex/intensity",
            "folds":list(REGULAR),"nomination":list(EARLY),"confirmation_only":"2019-21",
            "stress_fold":{"id":STRESS,"train":"2010–2012","eval":"2013–2014",
                           "role":"retrospective earlier chronological stress, excluded from nomination and promotion"},
            "budgets":list(SCREEN),"extensions":list(LATER),"seeds":list(SEEDS),"supplemental_seeds":list(EXTRA_SEEDS),
            "screen_rule":"At 100k require early seed42 Sharpe gain >=.05, or preserve Sharpe within .05 and CAGR within .02 with at least 20% lower mean drawdown; reject cash collapse or KL >=.075. Confirm top two by early Sharpe then CAGR.",
            "longer_rule":"Extend at most one confirmed contender to 250k only with positive early paired Sharpe and >=.05 early Sharpe improvement from 50k. Extend to 500k only if 250k passes all gates and early Sharpe improves by >=.05 from 100k.",
            "extra_seed_rule":"For the early-ranked confirmed leader at 100k, require aggregate 3-fold Sharpe gain >=.05 at matched 100k and at least one positive fold. Run fixed seeds 789/2027 at 100k as sensitivity.",
            "checkpoint_choice":"Only budgets passing the unchanged gates are promotable; rank them by early group Sharpe, CAGR, then earliest budget.",
            "promotion":PROMOTION,"ppo":asdict(Settings()),"reward":list(REWARD)}
    target=output/"design.json"
    if target.exists() and read(target)!=design:
        raise ValueError("Action design changed")
    if not target.exists():
        write(target,design)
    source=read(V4/"screening.json")
    from_v4=[dict(r,source="v4") for r in source if r["name"]=="Control" and r["budget"] in (*SCREEN,*LATER)]
    state=output/"results.json"
    rows=read(state) if state.exists() else from_v4

    def launch(pool,tasks,stage):
        idx={(r["name"],r["seed"],r["fold"],r["budget"]) for r in rows}
        pending=[]
        for name,seed,fold,budgets in tasks:
            if not all((name,seed,fold,budget) in idx for budget in budgets):
                pending.append(pool.submit(execute,(str(output),name,seed,fold,budgets)))
        for future in as_completed(pending):
            batch=future.result()
            rows.extend(row for row in batch if (row["name"],row["seed"],row["fold"],row["budget"]) not in idx)
            write(state,rows)
            print(stage,batch[-1]["name"],batch[-1]["seed"],batch[-1]["fold"],batch[-1]["budget"],flush=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        launch(pool,[(name,42,fold,SCREEN) for name in NAMES for fold in REGULAR],"B screen")
        baseline=early(rows,"Control",SCREEN[-1],(42,))
        promising=[]
        for name in NAMES:
            peer=early(rows,name,SCREEN[-1],(42,))
            gain=agg(peer)-agg(baseline)
            if stable(peer) and (gain>=.05 or (
                gain>=-.05 and agg(peer,"cagr")>=agg(baseline,"cagr")-.02 and
                agg(peer,"max_drawdown")<=.8*agg(baseline,"max_drawdown")
            )):
                promising.append(name)
        ranked=lambda names,budget:sorted(names,key=lambda n:(-agg(early(rows,n,budget)),-agg(early(rows,n,budget),"cagr"),n))
        candidates=ranked(promising,SCREEN[-1])[:2]
        write(output/"confirmation-plan.json",candidates)
        if candidates:
            launch(pool,[(name,seed,fold,SCREEN) for name in candidates for seed in SEEDS[1:] for fold in REGULAR],
                   "B confirmation")
        leader=ranked(candidates,SCREEN[-1])[0] if candidates else None
        extended=[]
        eligible=[name for name in candidates if agg(early(rows,name,SCREEN[-1]))>
                  agg(early(rows,"Control",SCREEN[-1])) and
                  agg(early(rows,name,SCREEN[-1]))-agg(early(rows,name,SCREEN[1]))>=.05]
        later=ranked(eligible,SCREEN[-1])[:1]
        benchmarks=read(V2/"results.json")["benchmarks"]
        checks={name:{str(SCREEN[-1]):gate(rows,benchmarks,name,SCREEN[-1])} for name in candidates}
        if later and monotonic()-start<6000:
            name,=later
            launch(pool,[(name,seed,fold,(LATER[0],)) for seed in SEEDS for fold in REGULAR],"B 250k")
            extended.append(LATER[0])
            checks[name][str(LATER[0])]=gate(rows,benchmarks,name,LATER[0])
            if all(checks[name][str(LATER[0])].values()) and (
                agg(early(rows,name,LATER[0]))-agg(early(rows,name,SCREEN[-1]))>=.05 and monotonic()-start<4500
            ):
                for seed in SEEDS:
                    for fold in REGULAR:
                        rel=Path("runs")/"Control"/f"seed{seed}-{fold}"
                        folder=output/rel
                        folder.mkdir(parents=True,exist_ok=True)
                        for suffix in ("zip","state","json"):
                            file=f"{LATER[0]}.{suffix}"
                            if not (folder/file).exists():
                                copy2(V4/rel/file,folder/file)
                launch(pool,[(n,seed,fold,(LATER[1],)) for n in ("Control",name) for seed in SEEDS for fold in REGULAR],
                       "B 500k")
                extended.append(LATER[1])
                checks[name][str(LATER[1])]=gate(rows,benchmarks,name,LATER[1])
        extra=[]
        if leader and agg(all_folds(rows,leader,SCREEN[-1]))-agg(all_folds(rows,"Control",SCREEN[-1]))>=.05 and any(
            agg(selected_rows(rows,leader,SCREEN[-1],(fold,),SEEDS))>
            agg(selected_rows(rows,"Control",SCREEN[-1],(fold,),SEEDS)) for fold in REGULAR
        ) and monotonic()-start<6000:
            extra=list(EXTRA_SEEDS)
            launch(pool,[(leader,seed,fold,(SCREEN[-1],)) for seed in extra for fold in REGULAR],"B extra")
        if leader and monotonic()-start<6000:
            launch(pool,[(name,seed,STRESS,(SCREEN[-1],)) for name in ("Control",leader) for seed in SEEDS],"B prior-fold stress")
    qualified=[(name,int(budget)) for name,gates in checks.items() for budget,checks in gates.items()
               if all(checks.values())]
    best=max(qualified,key=lambda pair:(agg(early(rows,*pair)),agg(early(rows,*pair),"cagr"),-pair[1]),default=None)
    usage=resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu=usage.ru_utime+usage.ru_stime-children_before.ru_utime-children_before.ru_stime
    write(output/"selection.json",{"resumed_driver_cpu_seconds":cpu,"candidates":candidates,"early_leader":leader,"checks":checks,
                                  "promoted":best,"extended":extended,"extra_seeds":extra,
                                  "wall_seconds":monotonic()-start})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    run(OUT,args.workers)

"""Registered sequential PPO hyperparameter search using historical development only."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import fcntl
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from cryptorl.etf.data import digest, write
from portfoliorl.v2.protocol import FOLDS, PROMOTION, REWARD, SEEDS
from portfoliorl.v2.run import OUTPUT as V2, promotion
from portfoliorl.v3.run import OUTPUT as V3, artifact_integrity
from portfoliorl.v4.stage_a import OUTPUT
from portfoliorl.v4.training import A_BUDGETS, SCREEN, SCHEDULE_HORIZON, Settings, execute

EARLY = tuple(name for name,_,_ in FOLDS[:2])
FINAL = FOLDS[2][0]
EXTRA_SEEDS = (789,2027)
CEILING = 3*3600
COMBINATIONS = 20
TOP = 3
EXT_BUDGETS = (*SCREEN,150528,200704,250880)
LONG = (500736,)


def read(path):
    return json.loads(path.read_text())


def intact():
    marker = artifact_integrity()
    marker["v3"] = {str(path.relative_to(V3)):digest(path) for path in sorted(V3.rglob("*"))
                    if path.is_file() and path.name!=".lock"}
    return marker


def fixed():
    exact = Settings()
    b = {f"B-rate-{ratio:g}":replace(exact,lr_factor=ratio) for ratio in (.1,.25,.5,2,4)}
    b |= {f"B-{schedule}":replace(exact,schedule=schedule) for schedule in ("linear","floor")}
    c = {f"C-gamma-{gamma:g}":replace(exact,gamma=gamma) for gamma in (.95,.97,.99,.999)}
    d = {f"D-entropy-{multiple:g}":replace(exact,ent_coef=.005*multiple) for multiple in (0,.25,.5,2,4)}
    d |= {f"D-clip-{clip:g}":replace(exact,clip_range=clip) for clip in (.05,.10,.15,.30)}
    d |= {f"D-kl-{target:g}":replace(exact,target_kl=target) for target in (.01,.02)}
    e = {f"E-rollout-{length}":replace(exact,n_steps=length) for length in (256,1024)}
    e |= {f"E-batch-{size}":replace(exact,batch_size=size) for size in (64,256)}
    e |= {f"E-epochs-{epochs}":replace(exact,n_epochs=epochs) for epochs in (5,20)}
    e |= {"E-gradient-0.25":replace(exact,max_grad_norm=.25),"E-value-0.25":replace(exact,vf_coef=.25)}
    return b|c|d|e


def quality(rows):
    """Reject cash collapse or large policy updates on the nomination slices."""
    return bool(rows) and all(row["scores"]["1"]["allocation"]["USD"]<.995 and
                              row["training"]["last_rollout"].get("approx_kl",0)<.075 and
                              row["training"]["last_rollout"].get("clip_fraction",0)<.55
                              for row in rows)


def selected_rows(rows,name,budget=SCREEN[-1],folds=EARLY,seeds=None):
    return [row for row in rows if row["name"]==name and row["budget"]==budget and row["fold"] in folds
            and (seeds is None or row["seed"] in seeds)]


def agg(rows,key="sharpe",cost="1"):
    return float(np.mean([row["scores"][cost][key] or 0. for row in rows]))


def rank(names,rows,budget=SCREEN[-1],folds=EARLY):
    by = {name:selected_rows(rows,name,budget,folds) for name in names}
    valid = [name for name,values in by.items() if quality(values)]
    return sorted(valid,key=lambda name:(-agg(by[name]),-agg(by[name],"cagr"),name))


def combine(options,rows):
    incumbent=asdict(Settings())
    def variation(option):
        return {key:value for key,value in asdict(option).items() if value!=incumbent[key]}
    families={}
    for family in "BCDE":
        members=[key for key in options if key.startswith(family)]
        qualified=rank(members,rows)
        if not qualified:
            qualified=sorted(members,key=lambda name:-agg(selected_rows(rows,name)))
        families[family]=qualified[:3]
    generator=np.random.default_rng(521)
    registered={*options.values(),Settings()}
    designs={}
    for _ in range(2000):
        chosen=generator.choice(list(families),size=int(generator.integers(2,5)),replace=False)
        names=[str(generator.choice(families[key],p=None)) for key in chosen]
        properties=incumbent.copy()
        for name in names:
            properties.update(variation(options[name]))
        candidate=Settings(**properties)
        try:
            candidate.validate(SCREEN)
        except ValueError:
            continue
        if candidate in registered:
            continue
        label=f"F-{len(designs)+1:02d}"
        registered.add(candidate)
        designs[label]=(candidate,names)
        if len(designs)==COMBINATIONS:
            return designs
    raise ValueError("Could not construct the registered combined budget")


def gate(rows,benchmarks,name,budget):
    by = [dict(config=r["name"],fold=r["fold"],seed=r["seed"],budget=50000,scores=r["scores"])
          for r in rows if r["budget"]==budget and r["seed"] in SEEDS and r["name"] in ("Control",name)]
    checks=promotion({"runs":by,"benchmarks":benchmarks},name)
    checks["no_cash_collapse"]=all(r["scores"]["1"]["allocation"]["USD"]<.995
                                  for r in by if r["config"]==name)
    return checks


def checkpoint_choice(rows,name,budgets):
    # Pick one common budget using only early selection folds and all original seeds.
    eligible=[]
    for budget in budgets:
        subset=selected_rows(rows,name,budget,EARLY,SEEDS)
        if len(subset)==len(EARLY)*len(SEEDS) and quality(subset):
            eligible.append((agg(subset),agg(subset,"cagr"),-budget))
    return -max(eligible)[2] if eligible else budgets[0]


def main(output=OUTPUT,workers=4):
    output.mkdir(parents=True,exist_ok=True)
    with (output/".search-lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(output,workers)


def run(output,workers):
    start=monotonic()
    before=output/"before.json"
    if not before.exists():
        write(before,intact())
    options=fixed()
    design={"folds":FOLDS,"early_nomination_folds":EARLY,"reserved_from_nomination":FINAL,
            "registered_benchmarks":digest(V2/"results.json"),"reward":REWARD,
            "seed42_budget":SCREEN,"confirmation_budgets":EXT_BUDGETS,
            "learning_rate_horizon":SCHEDULE_HORIZON,"original_seeds":SEEDS,"extra_seeds":EXTRA_SEEDS,
            "incumbent":asdict(Settings()),"fixed":{key:asdict(value) for key,value in options.items()},
            "gamma_lambda_stage":"Rank incumbent and four gamma variants on 2015–18, then screen 0.90/0.97/0.99 lambda at highest gamma.",
            "combined":"20 unique deterministic mixtures from the top three variations in each of B–E. Random seed 521, 2–4 families per mixture, incompatible minibatches rejected.",
            "nomination":"Three candidates ranked by 100352 mean Sharpe then CAGR on seed 42 early folds. Reject cash >=99.5%, KL >=.075 or clip fraction >=.55.",
            "checkpoint_selection":"Across original seeds choose one shared eligible budget by early-fold mean Sharpe then CAGR then earliest checkpoint.",
            "extension":"At most two challengers reach 250880. Require positive mean early-fold Sharpe and improvement over their own 50176 aggregate; up to one next candidate may extend as a diagnostic if no contender qualifies. 500736 only for a full 250880 gate pass, at least +0.05 early-fold Sharpe vs own 100352, and nonzero terminal LR.",
            "extra_confirmation":"If under 60 minutes, two extra seeds on the strongest original-seed candidate and Control, same selected budget. Extra seeds are sensitivity only; original thresholds stay fixed.",
            "promotion":PROMOTION,"time_ceiling_seconds":CEILING}
    path=output/"search-design.json"
    strict=json.loads(json.dumps(design))
    if path.exists() and read(path)!=strict:
        raise ValueError("V4 search registration changed")
    if not path.exists():
        write(path,strict)
    state=output/"screening.json"
    rows=read(state) if state.exists() else []
    attempted=output/"attempted.json"
    attempts=read(attempted) if attempted.exists() else {}

    def run_jobs(pool,entries,stage):
        futures={}
        if monotonic()-start>=CEILING-300:
            raise TimeoutError("Registered V4 wall-clock budget reached")
        indexes={(r["name"],r["fold"],r["seed"],r["budget"]) for r in rows}
        for name,config,seeds,budgets in entries:
            for fold,_,_ in FOLDS:
                for seed in seeds:
                    if all((name,fold,seed,budget) in indexes for budget in budgets):
                        continue
                    task=(str(output),name,asdict(config),seed,fold,budgets)
                    ident=f"{name}/{fold}/{seed}/{max(budgets)}"
                    attempts[ident]={"stage":stage,"status":"queued","settings":asdict(config)}
                    futures[pool.submit(execute,task)]=ident
        write(attempted,attempts)
        for future in as_completed(futures):
            ident=futures[future]
            try:
                returned=future.result()
            except (FloatingPointError,ValueError) as error:
                attempts[ident].update(status="failed",error=str(error))
                write(attempted,attempts)
                if "nan" not in str(error).lower() and not isinstance(error,FloatingPointError):
                    raise
                continue
            for row in returned:
                key=(row["name"],row["fold"],row["seed"],row["budget"])
                if key not in indexes:
                    rows.append(row)
                    indexes.add(key)
            attempts[ident]["status"]="completed"
            write(state,rows)
            write(attempted,attempts)
            print(stage,ident,"complete",flush=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        run_jobs(pool,[(name,settings,(42,),SCREEN) for name,settings in options.items()],"B–E")
        a=output/"stage-a.json"
        while not a.exists():
            if monotonic()-start>=CEILING:
                raise TimeoutError("Stage A has not completed")
            sleep(5)
        for row in read(a):
            if not any((r["name"],r["seed"],r["fold"],r["budget"])==
                       (row["name"],row["seed"],row["fold"],row["budget"]) for r in rows):
                rows.append(row)
        write(state,rows)
        gamma = rank(["Control",*[name for name in options if name.startswith("C-")]],rows)[0]
        cbase = asdict(Settings() if gamma=="Control" else options[gamma])
        adaptive={f"C-gae-{value:g}":Settings(**(cbase|{"gae_lambda":value})) for value in (.90,.97,.99)}
        write(output/"stage-c-gae-plan.json",{"parent":gamma,"variants":{name:asdict(cfg) for name,cfg in adaptive.items()}})
        run_jobs(pool,[(name,settings,(42,),SCREEN) for name,settings in adaptive.items()],"C-GAE")
        options |= adaptive
        combinations=combine(options,rows)
        write(output/"stage-f-plan.json",{name:{"settings":asdict(settings),"parents":parents}
                                          for name,(settings,parents) in combinations.items()})
        run_jobs(pool,[(name,settings,(42,),SCREEN) for name,(settings,_) in combinations.items()],"F")
        options |= {name:settings for name,(settings,_) in combinations.items()}
        nominees=rank(list(options),rows)[:TOP]
        write(output/"stage-g-plan.json",nominees)
        run_jobs(pool,[(name,options[name],SEEDS[1:],SCREEN) for name in nominees],"G-100k")

        pending=[]
        for name in nominees:
            end=selected_rows(rows,name,SCREEN[-1],EARLY,SEEDS)
            earlier=selected_rows(rows,name,SCREEN[1],EARLY,SEEDS)
            if quality(end) and agg(end)>max(0.,agg(earlier)):
                pending.append(name)
        longer=(pending or nominees[:1])[:2]
        write(output/"stage-g-250k-plan.json",longer)
        run_jobs(pool,[(name,options[name],SEEDS,EXT_BUDGETS) for name in longer],"G-250k")
        benchmarks=read(V2/"results.json")["benchmarks"]
        checks={name:{str(budget):gate(rows,benchmarks,name,budget)
                      for budget in ([SCREEN[-1],250880] if name in longer else [SCREEN[-1]])} for name in nominees}
        chosen={name:checkpoint_choice(rows,name,[SCREEN[-1],250880] if name in longer else [SCREEN[-1]])
                for name in nominees}
        passed=[name for name in nominees if all(checks[name][str(chosen[name])].values())]
        leader=max(nominees,key=lambda name:(agg(selected_rows(rows,name,chosen[name],EARLY,SEEDS)),
                                             agg(selected_rows(rows,name,chosen[name],EARLY,SEEDS),"cagr")))
        long_run=[name for name in longer if all(checks[name]["250880"].values()) and options[name].schedule!="linear"
                  and agg(selected_rows(rows,name,250880,EARLY,SEEDS))-
                      agg(selected_rows(rows,name,SCREEN[-1],EARLY,SEEDS))>=.05][:1]
        write(output/"stage-g-500k-plan.json",long_run)
        if long_run:
            run_jobs(pool,[("Control",Settings(),SEEDS,LONG),*( (name,options[name],SEEDS,LONG) for name in long_run)],"G-500k")
            for name in long_run:
                checks[name][str(LONG[0])]=gate(rows,benchmarks,name,LONG[0])
        extra=monotonic()-start<3600
        if extra:
            run_jobs(pool,[("Control",Settings(),EXTRA_SEEDS,(chosen[leader],)),
                           (leader,options[leader],EXTRA_SEEDS,(chosen[leader],))],"G-extra-seeds")
    after=intact()
    original=read(before)
    if any(original[key]!=after[key] for key in ("v2","v3","reserve")) or original["v1"]["research"]!=after["v1"]["research"]:
        raise ValueError("A previous research artifact changed")
    write(output/"after.json",after)
    write(output/"selection.json",{"nominees":nominees,"checkpoint_choice":chosen,"checks":checks,
                                   "best_early_confirmed":leader,"passed":passed,"extended_250k":longer,
                                   "extended_500k":long_run,"extra_seeds":list(EXTRA_SEEDS) if extra else [],
                                   "search_elapsed_seconds":monotonic()-start})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=OUTPUT)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    main(args.directory,args.workers)

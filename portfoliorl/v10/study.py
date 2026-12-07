"""Registered V10 ensemble evaluation and paired promotion checks."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict,replace
from functools import lru_cache
import argparse
import fcntl
import gzip
import json
from pathlib import Path
from time import perf_counter,time,process_time

import numpy as np
import torch

from cryptorl.etf.data import write
from portfoliorl.v2.protocol import PROMOTION,SEEDS
from portfoliorl.v2.run import OUTPUT as V2,make_env
from portfoliorl.v4.search import EARLY,EXTRA_SEEDS
from portfoliorl.v10.ensemble import Config,rollout
from portfoliorl.v10.inventory import FAMILIES,archived,build_inventory,context,fold_map,policy,protect,read

OUTPUT = V2.parent.parent/"etf_v10/development"
COSTS = (0,1,2)
FIXED = {
    "PPO250-seeds":Config(("PPO250",),(1.,)),"PPO100-seeds":Config(("PPO100",),(1.,)),
    "TQC100-seeds":Config(("TQC100",),(1.,)),"SAC100-seeds":Config(("SAC100",),(1.,)),
    "PPO250-TQC":Config(("PPO250","TQC100"),(.5,.5)),
    "PPO250-SAC":Config(("PPO250","SAC100"),(.5,.5)),
    "TQC-SAC":Config(("TQC100","SAC100"),(.5,.5)),
    "PPO250-TQC-SAC":Config(("PPO250","TQC100","SAC100"),(1/3,1/3,1/3)),
    "PPO75-TQC25":Config(("PPO250","TQC100"),(.75,.25)),
    "PPO25-TQC75":Config(("PPO250","TQC100"),(.25,.75)),
    "PPO50-TQC25-SAC25":Config(("PPO250","TQC100","SAC100"),(.5,.25,.25)),
    "PPO25-TQC50-SAC25":Config(("PPO250","TQC100","SAC100"),(.25,.5,.25)),
}
GRID = {**FIXED}
GRID.update({name+"-median":replace(FIXED[name],method="median")
             for name in ("PPO250-seeds","TQC100-seeds","PPO250-TQC","PPO250-TQC-SAC")})
GRID.update({name+"-consensus":replace(FIXED[name],method="consensus")
             for name in ("PPO250-TQC","PPO250-TQC-SAC")})


def save_replay(output,name,fold,cohort,cost,data):
    path = output/"replays"/name
    path.mkdir(parents=True,exist_ok=True)
    file = path/f"{fold}-{cohort}-cost{cost}.json.gz"
    with gzip.open(file,"wt",compresslevel=2) as stream:
        json.dump(data,stream,allow_nan=False,separators=(",",":"))


@lru_cache(maxsize=48)
def actors(family,seed,fold):
    _,predict = policy(family,seed,fold)
    return predict


def evaluate(task):
    output,name,config,fold,cohorts,adaptive = task
    start,cpu = perf_counter(),process_time()
    torch.set_num_threads(1)
    split,prepared = context(fold)
    expected = split.evaluation.strftime("%Y-%m-%d").tolist()
    rows = []
    for cohort,seeds in cohorts:
        loaded = {family:[(f"{family}:{seed}",actors(family,seed,fold)) for seed in seeds]
                  for family in config.families}
        results = {}
        for cost in COSTS:
            env = make_env(split,"Control",prepared,cost=cost)
            shadows = {key:make_env(split,"Control",prepared,cost=cost)
                       for group in loaded.values() for key,_ in group} if adaptive else None
            data = rollout(env,config,loaded,shadows)
            steps = data["replay"]
            if [r["date"] for r in steps]!=expected or any(r["cash"]<0 or min(r["shares"])<0 for r in steps):
                raise ValueError("Ensemble chronological or long-only accounting mismatch")
            save_replay(output,name,fold,cohort,cost,data)
            results[str(cost)] = data["metrics"]
        rows.append({"name":name,"fold":fold,"cohort":cohort,"member_seeds":list(seeds),"scores":results})
    return rows,{"name":name,"fold":fold,"wall_seconds":perf_counter()-start,"cpu_seconds":process_time()-cpu}


def avg(rows,key="sharpe",cost="1"):
    return float(np.mean([r["scores"][cost][key] or 0. for r in rows]))


def baseline_rows():
    result = []
    for fold in fold_map():
        for family in FAMILIES:
            for seed in (*SEEDS,*EXTRA_SEEDS):
                try:
                    scores = {str(c):archived(family,seed,fold,c)["metrics"] for c in COSTS}
                except FileNotFoundError:
                    if seed in SEEDS:
                        raise
                    continue
                result.append({"name":family,"fold":fold,"seed":seed,"scores":scores})
    return result


def promotion(full,reps,baseline,benchmarks,reference):
    """Use full portfolios for financial and fold gates and seed-aligned replicates for seed gate."""
    P = PROMOTION
    controls = [r for r in baseline if r["name"]==reference and r["seed"] in SEEDS]
    if len(full)!=3 or len(reps)!=9 or len(controls)!=9:
        raise ValueError("Promotion requires the three full and nine seed-aligned fold replays")
    fold_wins = sum(avg([r])>avg([a for a in controls if a["fold"]==r["fold"]]) for r in full)
    seed_wins = 0
    for seed in SEEDS:
        records = [r for r in reps if r["cohort"]==f"aligned-{seed}"]
        matched = [r for r in controls if r["seed"]==seed]
        if len(records)!=3 or {r["fold"] for r in records}!={r["fold"] for r in matched}:
            raise ValueError("Unpaired seed evidence")
        seed_wins += avg(records)>avg(matched)
    momentum = [{"scores":b["Monthly momentum"]} for b in benchmarks.values()]
    return {
        "sharpe_gain":avg(full)-avg(controls)>=P["min_sharpe_gain"],
        "cagr":avg(full,"cagr")-avg(controls,"cagr")>=P["min_standard_cagr_gain"],
        "fold_consistency":fold_wins>=P["min_positive_fold_and_seed_averages"],
        "seed_consistency":seed_wins>=P["min_positive_fold_and_seed_averages"],
        "momentum_sharpe":avg(full)>=avg(momentum)-P["momentum_max_sharpe_shortfall"],
        "momentum_cagr":avg(full,"cagr")>=avg(momentum,"cagr")-P["momentum_max_cagr_shortfall"],
        "drawdown":max(r["scores"]["1"]["max_drawdown"] for r in full)<=P["max_drawdown"] and
                   avg(full,"max_drawdown")-avg(controls,"max_drawdown")<=P["max_mean_drawdown_excess"],
        "double_cost":avg(full,cost="2")-avg(controls,cost="2")>=P["min_double_cost_sharpe_gain"],
        "no_cash_collapse":all(r["scores"]["1"]["allocation"]["USD"]<.995 for r in full),
    }


def run(output,workers):
    clock = time()
    before = output/"before.json"
    if not before.exists():
        write(before,protect())
    design = {"grid":{n:asdict(c) for n,c in GRID.items()},"folds":list(fold_map()),"seeds":list(SEEDS),
              "primary_reference":"PPO250","secondary_reference":"TQC100","costs":COSTS,"promotion":PROMOTION,
              "seed_replicates":"Cross-algorithm aligned replicates use the same one seed in each family. For a single-family ensemble use the two other seeds and compare to PPO of the held-out seed. Full ensembles use all three seeds within every family. Replicates share dates and checkpoints and are not independent market draws.",
              "ranking":"Rank full fixed and conditional challengers by mean 2015–2018 Sharpe then CAGR. 2019–2021 remains part of all promotion criteria but does not rank candidates. Report all gate passes; eligible V11 proposal uses the highest early-ranked passing ensemble.",
              "adaptive":"At most one shadow-weighted version of the strongest fixed mean cross-family ensemble. Trigger requires +.05 early full Sharpe and early CAGR within .01 of PPO250. Use only prior settled shadow returns, minimum 21 observations, trailing 63, half base weights plus half exponential tilt of capped daily mean/std score. Report fixed parent alongside adaptive.",
              "extra_seeds":"Two-member extra-seed cohorts evaluated for PPO100 and TQC100, where both stored checkpoints exist on every fold. Diagnostic only.",
              "diagnostics":"Top three full policies by early rank, all gate-passers, and four same-family equal-weight ensembles. Delays 1/5 and shuffles 117/371/812. For top cross-family profiles rerun all retained families from shared state after dropping each family.",
              "known_data":"2015–2021 repeatedly used in prior development, 2022–2025 consumed by V1. No reserve observations permitted.",
              "wall_limit_seconds":5400}
    design_file = output/"design.json"
    canonical = json.loads(json.dumps(design))
    if design_file.exists() and read(design_file)!=canonical:
        raise ValueError("Registered design changed")
    if not design_file.exists():
        write(design_file,canonical)
    torch.set_num_threads(1)
    inventory_path = output/"inventory.json"
    inventory = read(inventory_path) if inventory_path.exists() else build_inventory(output)
    source = baseline_rows()
    benchmarks = read(V2/"results.json")["benchmarks"]
    file = output/"results.json"
    state = read(file) if file.exists() else {"rows":[],"runtime":[],"baselines":source,"benchmarks":benchmarks}
    rows = state["rows"]
    options = GRID.copy()
    adaptive = []

    def launch(tasks):
        current = {(r["name"],r["fold"],r["cohort"]) for r in rows}
        latest = {pool.submit(evaluate,(output,n,c,f,[(k,s) for k,s in cohorts if (n,f,k) not in current],a)):(n,f)
                  for n,c,f,cohorts,a in tasks if any((n,f,k) not in current for k,_ in cohorts)}
        for future in as_completed(latest):
            n,f = latest[future]
            recorded,runtime = future.result()
            rows.extend(recorded)
            state["runtime"].append(runtime)
            write(file,state)
            print(n,f,len(recorded),f"{runtime['wall_seconds']:.1f}s",flush=True)

    def tasks(names,adaptive_run=False):
        for n in names:
            cfg = options[n]
            for fold in inventory:
                cohorts = [("full",SEEDS)]
                cohorts += [(f"aligned-{seed}",(seed,) if len(cfg.families)>1 else tuple(s for s in SEEDS if s!=seed))
                            for seed in SEEDS]
                if n in ("PPO100-seeds","TQC100-seeds") and all(
                    str(s) in inventory[fold]["families"][cfg.families[0]] for s in EXTRA_SEEDS
                ):
                    cohorts += [("extra",EXTRA_SEEDS)]
                yield n,cfg,fold,cohorts,adaptive_run

    def full(n,folds=None):
        return [r for r in rows if r["name"]==n and r["cohort"]=="full" and (folds is None or r["fold"] in folds)]

    def rank(names):
        return sorted(names,key=lambda key:(-avg(full(key,EARLY)),-avg(full(key,EARLY),"cagr"),key))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        launch(tasks(options))
        parent = rank([n for n in FIXED if len(FIXED[n].families)>1])[0]
        base = [r for r in source if r["name"]=="PPO250" and r["fold"] in EARLY and r["seed"] in SEEDS]
        if avg(full(parent,EARLY))>=avg(base)+.05 and avg(full(parent,EARLY),"cagr")>=avg(base,"cagr")-.01:
            name = parent+"-shadow63"
            options[name] = options[parent]
            adaptive = [name]
            launch(tasks(adaptive,True))
        ranked = rank(options)
        checks = {n:{ref:promotion(full(n),[r for r in rows if r["name"]==n and r["cohort"].startswith("aligned")],
                                    source,benchmarks,ref) for ref in ("PPO250","TQC100")} for n in ranked}
        promoted = [n for n in ranked if all(checks[n]["PPO250"].values())]
        diagnostic = list(dict.fromkeys((*ranked[:3],*promoted,*(n for n in FIXED if len(FIXED[n].families)==1))))
        ablations = {}
        ablations_jobs = []
        for n in diagnostic:
            cfg = options[n]
            if len(cfg.families)<2:
                continue
            for drop in cfg.families:
                indices = [i for i,f in enumerate(cfg.families) if f!=drop]
                key = f"{n}-without-{drop}"
                ablation = Config(tuple(cfg.families[i] for i in indices),tuple(cfg.weights[i] for i in indices),cfg.method)
                ablations[key] = {"parent":n,"removed":drop,"configuration":asdict(ablation)}
                ablations_jobs.extend((key,ablation,fold,[("full",SEEDS)],n in adaptive and len(indices)>1) for fold in inventory)
        launch(ablations_jobs)
    write(output/"selection.json",{"ranked":ranked,"best":ranked[0],"promoted":promoted,"checks":checks,
                                   "adaptive":adaptive,"adaptive_parent":parent,"diagnostic":diagnostic,
                                   "ablations":ablations,"options":{n:asdict(c) for n,c in options.items()},
                                   "wall_seconds":time()-clock})
    after = protect()
    if after!=read(before):
        raise ValueError("Protected artifacts changed")
    write(output/"after.json",after)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/".lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(OUTPUT,args.workers)

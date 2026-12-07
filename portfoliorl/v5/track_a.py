"""Preregistered exact extensions of the V4 incumbent learning curves."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import argparse
import json
from pathlib import Path
from shutil import copy2
from time import monotonic

import numpy as np

from cryptorl.etf.data import digest, write
from cryptorl.paths import ROOT
from portfoliorl.v2.protocol import FOLDS, PROMOTION, SEEDS
from portfoliorl.v4.search import EARLY, agg, gate, intact, selected_rows
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import Settings, execute

ROOT_OUT = ROOT/"runs/etf_v5/development"
OUT = ROOT_OUT/"track-a"
REFERENCE = 250880
BUDGETS = tuple(((n+511)//512)*512 for n in (375000,500000,750000,1000000,1500000,2000000))
FOLD_NAMES = tuple(name for name,_,_ in FOLDS)
EXTENSION = {"early_sharpe_gain":.03,"early_cagr_gain":0.,"positive_seed_mean_gains":2,
             "max_cash_per_cell":.995,"max_kl":.075}


def read(path):
    return json.loads(path.read_text())


def previous_integrity():
    previous = intact()
    previous["v4"] = {str(path.relative_to(V4)):digest(path) for path in sorted(V4.rglob("*"))
                      if path.is_file() and not path.name.startswith(".")}
    from cryptorl.etf.data import DEFAULT
    v1 = sorted((DEFAULT/"development").glob("*.zip"))
    previous["v1_training_checkpoints"] = {str(path.relative_to(ROOT)):digest(path) for path in v1}
    return previous


def record_integrity(output):
    if not (output/"before.json").exists():
        write(output/"before.json",previous_integrity())


def should_extend(reference, current):
    old = {(row["fold"],row["seed"]):row for row in reference if row["fold"] in EARLY}
    new = {(row["fold"],row["seed"]):row for row in current if row["fold"] in EARLY}
    assert set(old)==set(new) and len(new)==6
    diff = lambda key,field:(new[key]["scores"]["1"][field] or 0.)-(old[key]["scores"]["1"][field] or 0.)
    return {"sharpe":bool(np.mean([diff(k,"sharpe") for k in new])>=EXTENSION["early_sharpe_gain"]),
            "cagr":bool(np.mean([diff(k,"cagr") for k in new])>=EXTENSION["early_cagr_gain"]),
            "seeds":sum(bool(np.mean([diff(k,"sharpe") for k in new if k[1]==seed])>0) for seed in SEEDS)>=2,
            "stability":all(row["scores"]["1"]["allocation"]["USD"]<.995 and
                         row["training"]["last_rollout"].get("approx_kl",0)<.075 for row in new.values())}


def promotion(base, challenger):
    synthetic=[]
    for name,group in (("Control",base),("longer",challenger)):
        synthetic.extend(dict(row,name=name,budget=REFERENCE) for row in group)
    from portfoliorl.v2.run import OUTPUT as V2
    return gate(synthetic,read(V2/"results.json")["benchmarks"],"longer",REFERENCE)


def run(output,workers):
    start = monotonic()
    output.mkdir(parents=True,exist_ok=True)
    record_integrity(output)
    plan = {"reference":REFERENCE,"budgets":list(BUDGETS),"folds":list(FOLD_NAMES),
            "nomination_folds":list(EARLY),"seeds":list(SEEDS),"config":asdict(Settings()),
            "continue":EXTENSION,"promotion":PROMOTION,
            "probe":"375k justified by the incumbent's V4 100k→250k improvement. All subsequent rungs require every continuation check.",
            "recommendation":"Across tested rungs passing the unchanged promotion gates versus 250k, select early-fold aggregate Sharpe and CAGR, then earliest budget."}
    path=output/"design.json"
    if path.exists() and read(path)!=plan:
        raise ValueError("Track A design changed")
    if not path.exists():
        write(path,plan)
    base=[row for row in read(V4/"stage-a.json") if row["budget"]==REFERENCE]
    assert len(base)==9
    for row in base:
        dirname=f"seed{row['seed']}-{row['fold']}"
        destination=output/"runs"/"Control"/dirname
        destination.mkdir(parents=True,exist_ok=True)
        origin=V4/"runs"/"Control"/dirname
        for name in (f"{REFERENCE}.zip",f"{REFERENCE}.state",f"{REFERENCE}.json","settings.json"):
            path=destination/name
            if not path.exists():
                copy2(origin/name,path)
            if digest(path)!=digest(origin/name):
                raise ValueError("V4 continuation input hash mismatch")
    checkpoints={REFERENCE:base}
    decisions={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        last=REFERENCE
        for budget in BUDGETS:
            tasks=[(str(output),"Control",asdict(Settings()),seed,fold,(budget,))
                   for fold in FOLD_NAMES for seed in SEEDS]
            group=[]
            for job in as_completed([pool.submit(execute,task) for task in tasks]):
                cell,=job.result()
                group.append(cell)
                print("Track A",cell["fold"],cell["seed"],budget,flush=True)
            checkpoints[budget]=group
            checks=should_extend(checkpoints[last],group)
            decisions[budget]={"extension":checks,"promotion":promotion(base,group)}
            write(output/"results.json",{"checkpoints":checkpoints,"decisions":decisions})
            if not all(checks.values()) or monotonic()-start>6300:
                break
            last=budget
    qualified=[budget for budget,status in decisions.items() if all(status["promotion"].values())]
    best=max(qualified,key=lambda budget:(agg([r for r in checkpoints[budget] if r["fold"] in EARLY]),
                                        agg([r for r in checkpoints[budget] if r["fold"] in EARLY],"cagr"),-budget),
             default=REFERENCE)
    write(output/"selection.json",{"preferred_budget":best,"qualified":qualified,"wall_seconds":monotonic()-start})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    run(OUT,args.workers)

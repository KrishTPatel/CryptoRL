"""Preregistered V8 algorithm pilots, screening, refinement and confirmation."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import fcntl
import json
from time import time
import argparse

from cryptorl.etf.data import digest, write
from cryptorl.paths import ROOT
from portfoliorl.v2.protocol import PROMOTION, REWARD, SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v4.search import EARLY, EXTRA_SEEDS, agg, gate, selected_rows
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v7.audit import protection as previous
from portfoliorl.v7.study import OUTPUT as V7
from portfoliorl.v8.training import Configuration, BUDGETS, LONG, PILOT, cell, fold_map

OUTPUT = ROOT/"runs/etf_v8/development"
MID = BUDGETS[-1]
SAC, TD3, TQC = (Configuration(kind) for kind in ("SAC","TD3","TQC"))
GRID = {
    "SAC-base":SAC,"SAC-fixed":replace(SAC,entropy=.015),"SAC-slow":replace(SAC,rate=.0001),
    "SAC-recent":replace(SAC,buffer=10000),"SAC-discount":replace(SAC,gamma=.99),
    "TD3-base":TD3,"TD3-explore":replace(TD3,noise=.18),"TD3-quick":replace(TD3,rate=.001),
    "TD3-recent":replace(TD3,buffer=10000),"TD3-discount":replace(TD3,gamma=.99),
    "TQC-base":TQC,"TQC-fixed":replace(TQC,entropy=.015),
}
REFINE = {
    "SAC":{"buffer100k":{"buffer":100000},"fastUpdates":{"frequency":2},"smallBatch":{"batch":64},
           "lowTemperature":{"entropy":.003},"earlierLearning":{"warmup":1024}},
    "TD3":{"buffer100k":{"buffer":100000},"fastUpdates":{"frequency":2},"smallBatch":{"batch":64},
           "mildNoise":{"noise":.05},"slowTarget":{"tau":.0025}},
    "TQC":{"buffer100k":{"buffer":100000},"fastUpdates":{"frequency":2},"smallBatch":{"batch":64},
           "lowTemperature":{"entropy":.003},"earlierLearning":{"warmup":1024}},
}


def read(path):
    return json.loads(path.read_text())


def protect():
    out = previous()
    out["v7"] = {str(p.relative_to(V7)):digest(p) for p in sorted(V7.rglob("*"))
                 if p.is_file() and not p.name.startswith(".")}
    return out


def run(output,workers):
    before = output/"before.json"
    if not before.exists():
        write(before,protect())
    folds = tuple(fold_map())
    design = {"grid":{key:asdict(value) for key,value in GRID.items()},"refinement":REFINE,
              "folds":list(folds),"early_folds":list(EARLY),"seeds":list(SEEDS),"budgets":list(BUDGETS),
              "long":LONG,"pilot":PILOT,"costs":[0,1,2],"reward":list(REWARD),"promotion":PROMOTION,
              "data_history":"2010–14 previously used for training, 2015–21 reused for development; 2022–25 consumed by V1. Pre-2010 V7 history already used for training and excluded from V8 controls. No independent permitted research evaluation. 2019–21 excluded from ranking and checkpoint choice.",
              "pilot_rule":"All base families first, then remaining configurations if finite, validate after 8192 decisions. Reject pilot above 120 worker seconds or financially invalid evaluation. Require verified timeout bootstrapping.",
              "refinement_rule":"Take the two strongest available families by early-fold mean Sharpe then CAGR. Vary the registered knobs one at a time around each early-ranked parent; up to five genuinely distinct variants per family.",
              "confirmation_rule":"Select up to three on early folds at 100k seed42. Require Sharpe above Control and CAGR within 1pp of Control, or Sharpe within .05, drawdown <=80% Control and CAGR within 1pp.",
              "extension_rule":"Confirm using original seeds. Extend up to two if early Sharpe >= matched 100k control minus .05, CAGR within 1pp and Sharpe rises at least .03 from 50k. Select long only when early Sharpe improves .05 and CAGR declines by at most 1pp.",
              "extra_seed_rule":"If all 9 gates pass at chosen budget, add the two V4 seeds where resources permit as diagnostic only.",
              "bootstrap_rule":"If a confirmed original-history alternative beats matched Control by .10 early Sharpe, with early CAGR at least equal and positive all-fold Sharpe delta, compare its strongest 100k variant with V7 Bootstrap60-50 using all original seeds. Treat as secondary research and apply the unchanged promotion gates only if 9 paired cells are present.",
              "max_wall_seconds":7200}
    file = output/"design.json"
    canonical = json.loads(json.dumps(design))
    if file.exists() and read(file)!=canonical:
        raise ValueError("Registration changed")
    if not file.exists():
        write(file,canonical)
    start = file.stat().st_mtime
    result_path = output/"results.json"
    state = read(result_path) if result_path.exists() else {
        "rows":[dict(row,source="v4",algorithm="PPO") for row in read(V4/"screening.json")
                if row["name"]=="Control" and row["budget"] in (*BUDGETS,LONG)],"runtime":[],"failures":[]}
    rows = state["rows"]
    options = GRID.copy()
    write(result_path,state)

    def launch(jobs,stage):
        current = {(x["name"],x["seed"],x["fold"],x["budget"]) for x in rows}
        for offset in range(0,len(jobs),workers):
            if time()-start>6500:
                raise TimeoutError("Study reached registered scheduling limit")
            todo = {pool.submit(cell,(str(output),name,options[name],seed,fold,bs)):(name,seed,fold)
                    for name,seed,fold,bs in jobs[offset:offset+workers]
                    if any((name,seed,fold,b) not in current for b in bs)}
            for job in as_completed(todo):
                name,seed,fold = todo[job]
                try:
                    results,runtime = job.result()
                except (ValueError,ArithmeticError) as error:
                    state["failures"].append({"stage":stage,"name":name,"seed":seed,"fold":fold,"error":str(error)})
                    write(result_path,state)
                    print("Rejected",stage,name,fold,seed,error,flush=True)
                    continue
                for row in results:
                    key = name,seed,fold,row["budget"]
                    if key not in current:
                        rows.append(row)
                        current.add(key)
                state["runtime"].append(dict(runtime,stage=stage))
                write(result_path,state)
                print(stage,name,fold,seed,results[-1]["budget"],f"{runtime['wall_seconds']:.1f}s",flush=True)

    def group(name,budget=MID,seeds=SEEDS,periods=EARLY):
        return selected_rows(rows,name,budget,periods,seeds)

    def rank(names,seeds=SEEDS):
        return sorted(names,key=lambda name:(-agg(group(name,seeds=seeds)),-agg(group(name,seeds=seeds),"cagr"),name))

    def eligible(group):
        return bool(group) and all(r["scores"]["1"]["allocation"]["USD"]<.995 for r in group)

    def nominate(name):
        peer,g = group("Control",seeds=(42,)),group(name,seeds=(42,))
        return len(group(name,seeds=(42,),periods=folds))==3 and eligible(g) and (
            agg(g)>agg(peer) or (agg(g)>=agg(peer)-.05 and agg(g,"max_drawdown")<=.8*agg(peer,"max_drawdown"))
        ) and agg(g,"cagr")>=agg(peer,"cagr")-.01

    def pilot_ok(name):
        trial = group(name,PILOT,(42,),(folds[0],))
        resources = next((r for r in state["runtime"] if r["name"]==name and r["stage"]=="A pilot"),None)
        return bool(trial and resources and resources["wall_seconds"]<=120 and trial[0]["training"]["replay"]["time_limit_transitions"]>0)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        bases = ["SAC-base","TD3-base"]
        launch([(n,42,folds[0],(PILOT,)) for n in bases],"A pilot")
        others = [n for n in GRID if n not in bases and
                  (pilot_ok(f"{GRID[n].family}-base") if GRID[n].family!="TQC" else all(pilot_ok(b) for b in bases))]
        launch([(n,42,folds[0],(PILOT,)) for n in others],"A pilot")
        screen = [n for n in GRID if pilot_ok(n)]
        write(output/"pilot-selection.json",screen)
        launch([(n,42,f,BUDGETS) for n in screen for f in folds],"B screen")
        complete = [n for n in screen if len(group(n,seeds=(42,),periods=folds))==3 and eligible(group(n,seeds=(42,)))]
        ranked = rank(complete,(42,))
        parents = list({}.fromkeys(options[n].family for n in ranked))[:2]
        refinements = {}
        for family in parents:
            parent = next(n for n in ranked if options[n].family==family)
            known = set(options.values())
            for label,changed in REFINE[family].items():
                cfg = replace(options[parent],**changed)
                if cfg not in known:
                    name = f"{parent}-{label}"
                    refinements[name] = {"parent":parent,"configuration":asdict(cfg)}
                    options[name] = cfg
                    known.add(cfg)
        write(output/"refinement-plan.json",refinements)
        launch([(n,42,f,BUDGETS) for n in refinements for f in folds],"C refine")
        nominees = rank([n for n in (*complete,*refinements) if nominate(n)],(42,))[:3]
        write(output/"confirmation-plan.json",nominees)
        launch([(n,s,f,BUDGETS) for n in nominees for s in SEEDS[1:] for f in folds],"D confirm")
        confirmed = [n for n in nominees if len(group(n,periods=folds))==9]
        base = group("Control")
        extended = rank([n for n in confirmed if eligible(group(n)) and agg(group(n))>=agg(base)-.05
                         and agg(group(n),"cagr")>=agg(base,"cagr")-.01 and agg(group(n))>=agg(group(n,BUDGETS[1]))+.03])[:2]
        write(output/"extension-plan.json",extended)
        launch([(n,s,f,(LONG,)) for n in extended for s in SEEDS for f in folds],"D extend")
        extended = [n for n in extended if len(group(n,LONG,periods=folds))==9]
        chosen = {n:(LONG if n in extended and agg(group(n,LONG))>=agg(group(n))+.05
                     and agg(group(n,LONG),"cagr")>=agg(group(n),"cagr")-.01 else MID) for n in confirmed}
        bootstrap = rank([n for n in confirmed if agg(group(n))>=agg(base)+.10 and
                          agg(group(n),"cagr")>=agg(base,"cagr") and
                          agg(group(n,periods=folds))>agg(group("Control",periods=folds))])[:1]
        write(output/"bootstrap-plan.json",bootstrap)
        for parent in bootstrap:
            name = f"{parent}-bootstrap"
            options[name] = replace(options[parent],bootstrap=True)
            launch([(name,s,f,(MID,)) for s in SEEDS for f in folds],"E diversity")
            if len(group(name,periods=folds))==9:
                confirmed.append(name)
                chosen[name] = MID
        benchmarks = read(V2/"results.json")["benchmarks"]
        checks = {n:{str(b):gate(rows,benchmarks,n,b) for b in ((MID,LONG) if n in extended else (MID,))} for n in confirmed}
        winners = [n for n in confirmed if all(checks[n][str(chosen[n])].values())]
        for n in winners:
            if time()-start<5000 and len(group("Control",chosen[n],EXTRA_SEEDS,folds))==6:
                launch([(n,s,f,(chosen[n],)) for s in EXTRA_SEEDS for f in folds],"D extra")
        write(output/"selection.json",{"confirmed":confirmed,"leader":rank(confirmed)[0] if confirmed else None,
                                       "extended":extended,"chosen":chosen,"checks":checks,"promoted":winners,
                                       "bootstrap":bootstrap,"wall_seconds":time()-start})
    after = protect()
    if after!=read(before):
        raise ValueError("Protected artifacts changed")
    write(output/"after.json",after)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(OUTPUT,args.workers)

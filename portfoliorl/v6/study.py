"""Bounded architecture pilots, screening, confirmation and regularization."""

from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict,replace
import argparse
import json
from pathlib import Path
from time import monotonic,time

from cryptorl.etf.data import digest,write
from cryptorl.paths import ROOT
from portfoliorl.v2.protocol import FOLDS,PROMOTION,REWARD,SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v4.search import EARLY,EXTRA_SEEDS,agg,gate,quality,selected_rows
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v5.track_a import ROOT_OUT as V5,previous_integrity
from portfoliorl.v6.architecture import GRID
from portfoliorl.v6.training import BUDGETS,LONG,run_cell

OUTPUT=ROOT/"runs/etf_v6/development"
NAMES=tuple(name for name,_,_ in FOLDS)
MID=BUDGETS[-1]


def read(path):
    return json.loads(path.read_text())


def integrity():
    prior=previous_integrity()
    prior["v5"]={str(path.relative_to(V5)):digest(path) for path in sorted(V5.rglob("*"))
                 if path.is_file() and not path.name.startswith((".","tmp"))}
    return prior


def run(output,workers):
    start=monotonic()
    output.mkdir(parents=True,exist_ok=True)
    if not (output/"before.json").exists():
        write(output/"before.json",integrity())
    spec={"grid":{key:asdict(value) for key,value in GRID.items()},"folds":list(NAMES),
          "nomination":list(EARLY),"check_only":"2019-21","reward":list(REWARD),"promotion":PROMOTION,
          "budgets":list(BUDGETS),"long":LONG,
          "historical_usage":"2010–14 already used for training in previous experiments. 2015–21 repeatedly selected development models. 2022–25 consumed by V1. ETF reserve excluded.",
          "stress":"2013–14 replay from 2010–12 training; compare strongest confirmed and Control on original seeds. Not used by the nomination or promotion gate.",
          "pilot":"First fold seed42 at 25600 for every architecture. Require finite PPO output and feasible accounting. Reuse pilot checkpoint.",
          "confirm":"Up to three stable alternatives ranked on 2015–18 seed42 mean Sharpe then CAGR. Require improvement over early Control or Sharpe within .05 and mean drawdown <=80% Control.",
          "budget_rule":"One common budget per architecture, nominally 100352. Up to two unregularized finalists extend to 250880 if their original-seed early Sharpe is within .05 of matched Control and increased from 50k. Select longer only if early Sharpe rises at least .05. Same promotion checks at each budget.",
          "regularization":"Incumbent and early-ranked strongest confirmed alternative (or screen leader if none eligible). L2 0.0001 and 0.001, seed42 at 100k across all folds. Confirm one variant if both early Sharpe and CAGR improve versus its unregularized parent, and early Sharpe exceeds Control.",
          "extra_seeds":"If strongest confirmed at 100k improves all-fold Sharpe by .05 and at least one fold at matched budget while under 80 minutes, add 789 and 2027.",
          "limits":{"wall_seconds":7200,"recurrent_pilot_worker_seconds":180}}
    design=output/"design.json"
    canonical=json.loads(json.dumps(spec))
    if design.exists() and read(design)!=canonical:
        raise ValueError("V6 architecture registration changed")
    if not design.exists():
        write(design,canonical)
    else:
        start -= max(0.,time()-design.stat().st_mtime)
    path=output/"results.json"
    v4=read(V4/"screening.json")
    results=read(path) if path.exists() else {"rows":[dict(row,source="v4") for row in v4
                        if row["name"]=="Control" and row["budget"] in (*BUDGETS,LONG)],"runtime":[],"failures":[]}
    rows=results["rows"]
    write(path,results)
    def launch(pool,jobs,stage):
        if monotonic()-start>=6600:
            raise TimeoutError("V6 registered wall-clock limit")
        index={(r["name"],r["fold"],r["seed"],r["budget"]) for r in rows}
        futures={pool.submit(run_cell,(str(output),name,cfg,seed,fold,budgets)):(name,fold,seed)
                 for name,cfg,seed,fold,budgets in jobs
                 if any((name,fold,seed,budget) not in index for budget in budgets)}
        for future in as_completed(futures):
            name,fold,seed=futures[future]
            try:
                cells,resources=future.result()
            except (ValueError,RuntimeError) as error:
                if not any(key in str(error).lower() for key in ("nan","nonfinite","not finite")):
                    raise
                results["failures"].append({"stage":stage,"name":name,"fold":fold,"seed":seed,"error":str(error)})
                write(path,results)
                continue
            for cell in cells:
                key=cell["name"],cell["fold"],cell["seed"],cell["budget"]
                if key not in index:
                    rows.append(cell)
                    index.add(key)
            resources["stage"]=stage
            results["runtime"].append(resources)
            write(path,results)
            print(stage,name,fold,seed,cells[-1]["budget"],f"{resources['wall_seconds']:.1f}s",flush=True)

    def cohort(name,budget=MID,seeds=SEEDS,folds=EARLY):
        return selected_rows(rows,name,budget,folds,seeds)

    def rank(names,budget=MID,seeds=SEEDS):
        return sorted(names,key=lambda name:(-agg(cohort(name,budget,seeds)),-agg(cohort(name,budget,seeds),"cagr"),name))

    def screen_ready(name,base):
        group=cohort(name,MID,(42,))
        return len(group)==2 and quality(group) and (
            agg(group)>agg(base) or (agg(group)>=agg(base)-.05 and
                                    agg(group,"max_drawdown")<=.8*agg(base,"max_drawdown")))

    options=GRID.copy()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        launch(pool,[(name,cfg,42,NAMES[0],(BUDGETS[0],)) for name,cfg in options.items() if name!="Control"],"A pilot")
        feasible=[]
        for name,cfg in options.items():
            if name=="Control":
                continue
            pilot=cohort(name,BUDGETS[0],(42,),(NAMES[0],))
            resources=next((item for item in results["runtime"] if item["stage"]=="A pilot" and item["name"]==name),None)
            if pilot and pilot[0]["training"]["last_rollout"].get("approx_kl",1)<.075 and (
                not cfg.lstm or resources and resources["wall_seconds"]<=180
            ):
                feasible.append(name)
        write(output/"pilot-selection.json",feasible)
        launch(pool,[(name,options[name],42,fold,BUDGETS) for name in feasible for fold in NAMES],"B screen")
        screened=[name for name in feasible if len(cohort(name,MID,(42,),NAMES))==3]
        baseline=cohort("Control",MID,(42,))
        nominees=rank([name for name in screened if screen_ready(name,baseline)],seeds=(42,))[:3]
        write(output/"confirmation-plan.json",nominees)
        launch(pool,[(name,options[name],seed,fold,BUDGETS) for name in nominees
                     for seed in SEEDS[1:] for fold in NAMES],"C confirmation")
        finalists=[name for name in nominees if len(cohort(name,MID,SEEDS,NAMES))==9]
        long=rank([name for name in finalists if quality(cohort(name)) and
                   agg(cohort(name))>=agg(cohort("Control"))-.05 and
                   agg(cohort(name))>agg(cohort(name,50176))])[:2]
        write(output/"extension-plan.json",long)
        launch(pool,[(name,options[name],seed,fold,(LONG,)) for name in long
                     for seed in SEEDS for fold in NAMES],"C 250k")
        best=rank(finalists)[0] if finalists else rank(screened,seeds=(42,))[0]
        parents={}
        for name in ("Control",best):
            for decay in (1e-4,1e-3):
                label=f"{name}-l2-{decay:g}"
                options[label]=replace(options[name],decay=decay)
                parents[label]=name
        write(output/"regularization-plan.json",{k:{"parent":v,"config":asdict(options[k])} for k,v in parents.items()})
        launch(pool,[(name,options[name],42,fold,BUDGETS) for name in parents for fold in NAMES],"D regularization")
        reg=rank([name for name,parent in parents.items() if len(cohort(name,MID,(42,),NAMES))==3 and
                  quality(cohort(name,MID,(42,))) and
                  agg(cohort(name,MID,(42,)))>max(agg(cohort(parent,MID,(42,))),agg(baseline)) and
                  agg(cohort(name,MID,(42,)),"cagr")>agg(cohort(parent,MID,(42,)),"cagr")],seeds=(42,))[:1]
        write(output/"regularization-confirmation.json",reg)
        launch(pool,[(name,options[name],seed,fold,BUDGETS) for name in reg for seed in SEEDS[1:]
                     for fold in NAMES],"D confirmation")
        finalists += [name for name in reg if len(cohort(name,MID,SEEDS,NAMES))==9]
        leader=rank(finalists)[0] if finalists else None
        extra=False
        if leader and monotonic()-start<4800:
            delta=agg(cohort(leader,MID,SEEDS,NAMES))-agg(cohort("Control",MID,SEEDS,NAMES))
            if delta>=.05 and any(agg(cohort(leader,MID,SEEDS,(fold,)))>agg(cohort("Control",MID,SEEDS,(fold,))) for fold in NAMES):
                launch(pool,[(leader,options[leader],seed,fold,(MID,)) for seed in EXTRA_SEEDS for fold in NAMES],"C extra seeds")
                extra=True
        if leader and monotonic()-start<6200:
            launch(pool,[(name,options[name],seed,"2013-14",(MID,)) for name in ("Control",leader)
                         for seed in SEEDS],"C chronological stress")
    benchmarks=read(V2/"results.json")["benchmarks"]
    promotion_rows=[row for row in rows if row["fold"] in NAMES]
    gates={name:{str(budget):gate(promotion_rows,benchmarks,name,budget)
                 for budget in ([MID,LONG] if name in long else [MID])} for name in finalists}
    chosen={name:(LONG if name in long and agg(cohort(name,LONG))-agg(cohort(name))>=.05 else MID)
            for name in finalists}
    promoted=[name for name in finalists if all(gates[name][str(chosen[name])].values())]
    write(output/"selection.json",{"confirmed":finalists,"leader":leader,"extended":long,"chosen":chosen,
                                   "extra":extra,"promoted":promoted,"checks":gates,"wall_seconds":monotonic()-start})
    after=integrity()
    if after!=read(output/"before.json"):
        raise ValueError("A prior research artifact or paper ledger changed")
    write(output/"after.json",after)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    run(OUTPUT,args.workers)

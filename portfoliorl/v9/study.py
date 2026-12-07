"""V9 registered screening, confirmation and PPO transfer."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict,replace
import argparse
import fcntl
import json
from time import time

from cryptorl.etf.data import digest,write
from cryptorl.paths import ROOT
from portfoliorl.v2.protocol import ARCH,PROMOTION,REWARD,SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v4.search import EARLY,EXTRA_SEEDS,agg,gate,selected_rows
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v8.study import OUTPUT as V8,protect as earlier
from portfoliorl.v9.hybrid import grid,read
from portfoliorl.v9.prediction import BLOCKS,MODELS,TARGETS
from portfoliorl.v9.training import BUDGETS,LONG,TQC_CONFIG,fit,fold_map

OUTPUT = ROOT/"runs/etf_v9/development"
MID = BUDGETS[-1]


def protect():
    base = earlier()
    base["v8"] = {str(p.relative_to(V8)):digest(p) for p in sorted(V8.rglob("*"))
                  if p.is_file() and not p.name.startswith(".")}
    return base


def run(output,workers):
    manifest = read(output/"prediction-manifest.json")
    folds = tuple(fold_map())
    options = grid(manifest["selection"])
    options = dict(list(options.items())[:9])
    predictive_names = list(options)
    neutral = set()
    if options:
        widths = {}
        for name,profile in options.items():
            width = sum(1 if representation=="market" else 4 for _,representation in profile.components)
            widths.setdefault(width,name)
        for width in sorted(widths)[:2]:
            label = f"TQC-Zero-{width}"
            options[label] = options[widths[width]]
            neutral.add(label)
    design = {"predictor_models":MODELS,"predictor_targets":TARGETS,"predictor_validation":BLOCKS,
              "profiles":{k:asdict(p) for k,p in options.items()},"neutral":sorted(neutral),
              "prediction_manifest_sha256":digest(output/"prediction-manifest.json"),"folds":folds,
              "V8_TQC":asdict(TQC_CONFIG),"PPO_arch":ARCH,"reward":REWARD,"promotion":PROMOTION,
              "selection_folds":EARLY,"original_seeds":SEEDS,"budgets":BUDGETS,"long":LONG,
              "nomination":"Among seed42 portfolios with cash <99.5% in both early folds, require early Sharpe > TQC and CAGR within 1pp, or Sharpe within .05 of TQC, drawdown <= 80% of TQC and CAGR within 1pp. Rank by early Sharpe then CAGR, up to 3.",
              "extension":"At most one confirmed TQC model can extend if its early 100k Sharpe rises by .12 relative to 50k and beats early TQC by .10 with CAGR at least matched. Choose 250k only if early Sharpe improves another .05 and CAGR declines by no more than 1pp.",
              "transfer":"Use strongest confirmed ranked early at 100k. If none, choose an exploratory seed42 transfer only if the strongest screened prediction improves early Sharpe or early net return over TQC. Confirm PPO on 3 seeds if nomination was confirmed or PPO seed42 beats matched PPO on early Sharpe with CAGR within 1pp. Extend only at >=.05 early Sharpe gain vs PPO and >=.10 early Sharpe gain from prior checkpoint, with CAGR at least matched.",
              "extra_seeds":"If a candidate passes all nine gates at selected budget and archived paired controls exist, run diagnostic seeds 789 and 2027, subject to wall budget.",
              "overall":"Different preferred budgets are contextual. A matched promotion alone does not establish overall superiority. Require improvement in development Sharpe and net return versus both preferred references plus corroboration from independent evaluation or durable timing diagnostics; no unused permitted independent period is known.",
              "predictive_benchmarks":"Monthly, all cash initially. DefensiveRank selects two lowest modeled loss probabilities with equal weights, reserving 25% cash when their mean exceeds 0.20. DefensiveInverse uses weights proportional to (0.05 + p_loss) inverse, with the same cash rule. Compare the same rules with matured historical class frequency.",
              "history":"2004–09 used for predictor calibration and V7 training, 2010–14 used in prior RL training, 2015–21 repeatedly studied development, 2022–25 consumed by frozen V1. 2019–21 excluded from nomination and checkpoint decisions. No new holdout.",
              "wall_limit":7200}
    design_file = output/"design.json"
    canonical = json.loads(json.dumps(design))
    if design_file.exists() and read(design_file)!=canonical:
        raise ValueError("Study registration changed")
    if not design_file.exists():
        write(design_file,canonical)
    start = design_file.stat().st_mtime
    before = output/"before.json"
    if not before.exists():
        write(before,protect())
    path = output/"results.json"
    ppo = [dict(r,algorithm="PPO",source="v4",disk_name="Control") for r in read(V4/"screening.json")
           if r["name"]=="Control" and r["budget"] in (*BUDGETS,LONG)]
    tqc = [dict(r,name="TQC-Control",source="v8",disk_name=r["name"]) for r in read(V8/"results.json")["rows"]
           if r["name"]=="TQC-base-buffer100k" and r["budget"] in (*BUDGETS,LONG)]
    state = read(path) if path.exists() else {"rows":ppo+tqc,"runtime":[],"failures":[]}
    rows = state["rows"]

    def launch(jobs,stage):
        known = {(r["name"],r["seed"],r["fold"],r["budget"]) for r in rows}
        for offset in range(0,len(jobs),workers):
            if time()-start>=6500:
                raise TimeoutError("V9 registered scheduling limit")
            tasks = {pool.submit(fit,(str(output),n,options[n],s,f,b,n in neutral)):(n,s,f)
                     for n,s,f,b in jobs[offset:offset+workers] if any((n,s,f,k) not in known for k in b)}
            for future in as_completed(tasks):
                n,s,f = tasks[future]
                try:
                    cells,runtime = future.result()
                except (ValueError,ArithmeticError) as error:
                    state["failures"].append({"name":n,"seed":s,"fold":f,"stage":stage,"error":str(error)})
                    write(path,state)
                    print("Rejected",n,s,f,error,flush=True)
                    continue
                for cell in cells:
                    key = n,s,f,cell["budget"]
                    if key not in known:
                        rows.append(cell)
                        known.add(key)
                state["runtime"].append(dict(runtime,stage=stage))
                write(path,state)
                print(stage,n,s,f,cells[-1]["budget"],f"{runtime['wall_seconds']:.1f}s",flush=True)

    def group(name,budget=MID,seeds=SEEDS,periods=EARLY):
        return selected_rows(rows,name,budget,periods,seeds)

    def rank(names,seeds=SEEDS):
        return sorted(names,key=lambda n:(-agg(group(n,seeds=seeds)),-agg(group(n,seeds=seeds),"cagr"),n))

    def quality(g):
        return bool(g) and all(r["scores"]["1"]["allocation"]["USD"]<.995 for r in g)

    def nominate(n,baseline):
        g,b = group(n,seeds=(42,)),group(baseline,seeds=(42,))
        return len(group(n,seeds=(42,),periods=folds))==3 and quality(g) and (
            agg(g)>agg(b) or agg(g)>=agg(b)-.05 and agg(g,"max_drawdown")<=.8*agg(b,"max_drawdown")
        ) and agg(g,"cagr")>=agg(b,"cagr")-.01

    write(path,state)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        launch([(n,42,folds[0],BUDGETS[:1]) for n in options],"A feasibility")
        passes = [name for name in options if group(name,BUDGETS[0],(42,),folds[:1])]
        launch([(n,42,f,BUDGETS) for n in passes for f in folds],"B screen")
        eligible = [n for n in predictive_names if n in passes and nominate(n,"TQC-Control")]
        nominees = rank(eligible,(42,))[:3]
        write(output/"confirmation-plan.json",nominees)
        launch([(n,s,f,BUDGETS) for n in nominees for s in SEEDS[1:] for f in folds],"C confirm")
        confirmed = [n for n in nominees if len(group(n,periods=folds))==9]
        ranked = rank(confirmed)
        selected = ranked[:1]
        source = selected[0] if selected else None
        reference = group("TQC-Control")
        long = [n for n in ranked if quality(group(n)) and agg(group(n))>=agg(group(n,BUDGETS[1]))+.12 and
                agg(group(n))>=agg(reference)+.10 and agg(group(n),"cagr")>=agg(reference,"cagr")][:1]
        chosen = {n:MID for n in confirmed}
        base_ablations = [n for n in neutral if source and
                          options[n].components==options[source].components and n in passes]
        if source and not base_ablations:
            width = sum(1 if r=="market" else 4 for _,r in options[source].components)
            base_ablations = [n for n in neutral if n in passes and
                              sum(1 if r=="market" else 4 for _,r in options[n].components)==width]
        launch([(n,s,f,(MID,)) for n in base_ablations for s in SEEDS[1:] for f in folds],"E retrain neutral")
        if not source:
            available = [n for n in predictive_names if len(group(n,seeds=(42,),periods=folds))==3 and
                         quality(group(n,seeds=(42,)))]
            early_control = group("TQC-Control",seeds=(42,))
            promising = [n for n in available if agg(group(n,seeds=(42,)))>agg(early_control) or
                         agg(group(n,seeds=(42,)),"net_return")>agg(early_control,"net_return")]
            best = rank(promising,(42,))
            source = best[0] if best else None
        ppo_name = f"PPO-{source}" if source else None
        if ppo_name:
            options[ppo_name] = replace(options[source],family="PPO")
            launch([(ppo_name,42,f,BUDGETS) for f in folds],"D transfer screen")
            if selected or nominate(ppo_name,"Control"):
                launch([(ppo_name,s,f,BUDGETS) for s in SEEDS[1:] for f in folds],"D transfer confirm")
                if len(group(ppo_name,periods=folds))==9:
                    confirmed.append(ppo_name)
                    chosen[ppo_name] = MID
                    a,b = group(ppo_name),group("Control")
                    if agg(a)>=agg(b)+.05 and agg(a)>=agg(group(ppo_name,BUDGETS[1]))+.10 and agg(a,"cagr")>=agg(b,"cagr"):
                        long.append(ppo_name)
        write(output/"extension-plan.json",long)
        launch([(n,s,f,(LONG,)) for n in long for s in SEEDS for f in folds],"C/D extended")
        long = [n for n in long if len(group(n,LONG,periods=folds))==9]
        for n in long:
            if agg(group(n,LONG))>=agg(group(n))+.05 and agg(group(n,LONG),"cagr")>=agg(group(n),"cagr")-.01:
                chosen[n] = LONG
        bmarks = read(V2/"results.json")["benchmarks"]
        def checks(n,budget):
            baseline = "Control" if options[n].family=="PPO" else "TQC-Control"
            pair = [dict(r,name="Control") if r["name"]==baseline else r for r in rows if r["name"] in (baseline,n)]
            return gate(pair,bmarks,n,budget)
        gates = {n:{str(b):checks(n,b) for b in ((MID,LONG) if n in long else (MID,))} for n in confirmed}
        promoted = [n for n in confirmed if all(gates[n][str(chosen[n])].values())]
        for n in promoted:
            baseline = "Control" if options[n].family=="PPO" else "TQC-Control"
            if time()-start<5000 and len(group(baseline,chosen[n],EXTRA_SEEDS,folds))==6:
                launch([(n,s,f,(chosen[n],)) for s in EXTRA_SEEDS for f in folds],"E diagnostic seeds")
        write(output/"selection.json",{"confirmed":confirmed,"ranked_tqc":ranked,"chosen":chosen,
              "long":long,"promoted":promoted,"checks":gates,"transfer":ppo_name,"neutral_retrains":base_ablations,
              "overall_preference":"retain V8 TQC (100352) and V1 PPO (250880) as the established research references",
              "options":{name:asdict(p) for name,p in options.items()},"wall_seconds":time()-start})
    after = protect()
    if after!=read(before):
        raise ValueError("Protected artifacts changed")
    write(output/"after.json",after)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    with (OUTPUT/".lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(OUTPUT,args.workers)

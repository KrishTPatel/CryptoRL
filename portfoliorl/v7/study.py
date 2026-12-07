"""Registered, staged V7 screening and paired confirmation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import fcntl
import json
from time import time

from cryptorl.etf.data import digest, write
from cryptorl.paths import ROOT
from portfoliorl.v2.protocol import PROMOTION, REWARD, SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v4.search import EARLY, EXTRA_SEEDS, agg, gate, quality, selected_rows
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v7.audit import audit, protection
from portfoliorl.v7.environment import GRID
from portfoliorl.v7.training import BUDGETS, LONG, fold_map, run_cell

OUTPUT = ROOT/"runs/etf_v7/development"
MID = BUDGETS[-1]


def read(path):
    return json.loads(path.read_text())


def run(output, workers):
    before = output/"before.json"
    if not before.exists():
        write(before,protection())
    audit_path = output/"historical-audit.json"
    history = read(audit_path) if audit_path.exists() else audit(output)
    names = tuple(fold_map())
    options = {name:cfg for name,cfg in GRID.items()
               if (cfg.history!="expanded" or all("expanded" in x for x in history.values()))
               and (not cfg.auxiliary or all("auxiliary" in x for x in history.values()))
               and (not cfg.synthetic or all(x["synthetic"][str(cfg.block)]["passes"] for x in history.values()))}
    design = output/"design.json"
    spec = {"grid":{k:asdict(v) for k,v in options.items()},"excluded":sorted(GRID.keys()-options.keys()),
            "costs":[0,1,2],"folds":list(names),"nomination_folds":list(EARLY),"seeds":list(SEEDS),
            "budgets":list(BUDGETS),"extension":LONG,"reward":list(REWARD),"promotion":PROMOTION,
            "data_manifest_sha256":digest(output/"data/provenance.json"),
            "screen_rule":"Among stable candidates, rank by 2015–18 mean Sharpe then CAGR. Require Sharpe above matched Control with CAGR within 1 pp, or Sharpe within .05 and drawdown <= 80% of Control, with CAGR within 1 pp. Nominate up to four.",
            "extension_rule":"Up to two confirmed candidates with early Sharpe >= Control minus .05, improving at least .03 from 50k to 100k and CAGR within 1 pp. Choose 250k only for at least .05 gain in early Sharpe and CAGR within 1 pp of candidate 100k. Apply identical promotion gates afterwards.",
            "extra_seeds_rule":"At selected budget, if a candidate passes all nine gates on the original seeds, add V4 seeds 789 and 2027 with paired controls when resources permit. Require their pooled Sharpe delta >= 0 for promotion.",
            "combination_rule":"Test one combination only when two individually confirmed mechanisms beat early Control by .05 Sharpe with CAGR at least equal, and broad consistency. Rank eligible pairs by their individual early Sharpes. Screen three folds, then confirm if it beats both parents on the early folds and qualifies under the single-mechanism screen rule.",
            "known_exposure":"2010–14 used for earlier training, 2015–21 reused development, 2022–25 consumed V1 test; no fresh permitted historical evaluation window. 2004–09 used as expanded training only.",
            "synthetic":"48 deterministic fold-specific aligned block paths per block length. Sample with replacement at episode boundaries, natural real-only fitted normalizer. Simulated path dates are indices, not distinct market history.",
            "cost_randomization":"Uniform episode cost multipliers centered at 1 and bounded inside the existing 0x–2x research stress grid. Fee and slippage vary together; multiplier unobserved. Prior-bar information and original cost features only.",
            "wall_clock_limit_seconds":7200}
    canonical = json.loads(json.dumps(spec))
    if design.exists() and read(design)!=canonical:
        raise ValueError("Registered design changed")
    if not design.exists():
        write(design,canonical)
    started = design.stat().st_mtime
    path = output/"results.json"
    state = read(path) if path.exists() else {
        "rows":[dict(row,source="v4") for row in read(V4/"screening.json")
                if row["name"]=="Control" and row["budget"] in (*BUDGETS,LONG)],
        "runtime":[],"failures":[]}
    rows = state["rows"]

    def launch(jobs,stage):
        index = {(r["name"],r["fold"],r["seed"],r["budget"]) for r in rows}
        for group_start in range(0,len(jobs),workers*2):
            if time()-started >= 6600:
                raise TimeoutError("Registered wall-time limit reached")
            pending = {}
            for name,seed,fold,budgets in jobs[group_start:group_start+workers*2]:
                if any((name,fold,seed,b) not in index for b in budgets):
                    cfg = options[name]
                    pending[pool.submit(run_cell,(str(output),name,cfg,seed,fold,budgets))] = name,seed,fold
            for future in as_completed(pending):
                name,seed,fold = pending[future]
                try:
                    cells,runtime = future.result()
                except (ValueError, ArithmeticError) as error:
                    state["failures"].append({"stage":stage,"name":name,"seed":seed,"fold":fold,"error":str(error)})
                    write(path,state)
                    print("Rejected",stage,name,fold,seed,error,flush=True)
                    continue
                for cell in cells:
                    key = name,fold,seed,cell["budget"]
                    if key not in index:
                        rows.append(cell)
                        index.add(key)
                state["runtime"].append(dict(runtime,stage=stage))
                write(path,state)
                print(stage,name,fold,seed,cells[-1]["budget"],f"{runtime['wall_seconds']:.1f}s",flush=True)

    def cohort(name,budget=MID,seeds=SEEDS,folds=EARLY):
        return selected_rows(rows,name,budget,folds,seeds)

    def rank(candidates,seeds=SEEDS):
        return sorted(candidates,key=lambda key:(-agg(cohort(key,seeds=seeds)),-agg(cohort(key,seeds=seeds),"cagr"),key))

    def screen(name):
        group,control = cohort(name,seeds=(42,)),cohort("Control",seeds=(42,))
        return len(cohort(name,seeds=(42,),folds=names))==3 and quality(group) and (
            agg(group)>agg(control) or (agg(group)>=agg(control)-.05 and
                                       agg(group,"max_drawdown")<=.8*agg(control,"max_drawdown"))
        ) and agg(group,"cagr")>=agg(control,"cagr")-.01

    with ProcessPoolExecutor(max_workers=workers) as pool:
        alternatives = [name for name in options if name!="Control"]
        launch([(name,42,names[0],(BUDGETS[0],)) for name in alternatives],"A pilot")
        feasible = [name for name in alternatives if cohort(name,BUDGETS[0],(42,),names[:1]) and
                    cohort(name,BUDGETS[0],(42,),names[:1])[0]["training"]["last_rollout"]["approx_kl"]<.075]
        write(output/"pilot-selection.json",feasible)
        launch([(name,42,fold,BUDGETS) for name in feasible for fold in names],"B screen")
        nominees = rank([name for name in feasible if screen(name)],(42,))[:4]
        write(output/"confirmation-plan.json",nominees)
        launch([(name,seed,fold,BUDGETS) for name in nominees for seed in SEEDS[1:] for fold in names],"C confirm")
        confirmed = [name for name in nominees if len(cohort(name,folds=names))==9]
        # Only compatible, individually confirmed, non-overlapping interventions are eligible.
        pairs = [("Extended",name) for name in ("Episode63","Episode126","Episode504","EpisodeMixed","CostsModerate","CostsWide")]
        pairs += [(episode,initial) for episode in ("Episode63","Episode126","Episode504","EpisodeMixed")
                  for initial in ("InitialTemplates","InitialDirichlet")]
        base = cohort("Control")
        supported = {name for name in confirmed if agg(cohort(name))>=agg(base)+.05 and
                     agg(cohort(name),"cagr")>=agg(base,"cagr") and
                     all(agg(cohort(name,folds=(f,)))>agg(cohort("Control",folds=(f,))) for f in EARLY)}
        eligible_pairs = [pair for pair in pairs if set(pair)<=supported]
        combo = []
        if eligible_pairs:
            a,b = max(eligible_pairs,key=lambda pair:sum(agg(cohort(name)) for name in pair))
            label = f"{a}+{b}"
            default = GRID["Control"]
            overrides = {k:v for k,v in asdict(options[b]).items() if v!=getattr(default,k)}
            options[label] = replace(options[a],**overrides)
            combo = [label]
            write(output/"combination-plan.json",{"name":label,"parents":[a,b],"design":asdict(options[label])})
            launch([(label,42,fold,BUDGETS) for fold in names],"D screen")
            if screen(label) and agg(cohort(label,seeds=(42,)))>max(agg(cohort(p,seeds=(42,))) for p in (a,b)):
                launch([(label,seed,fold,BUDGETS) for seed in SEEDS[1:] for fold in names],"D confirm")
                if len(cohort(label,folds=names))==9:
                    confirmed.append(label)
        else:
            write(output/"combination-plan.json",{"eligible_pairs":[],"individually_supported":sorted(supported)})
        extended = rank([name for name in confirmed if quality(cohort(name)) and
                         agg(cohort(name))>=agg(base)-.05 and agg(cohort(name,BUDGETS[1]))+.03<=agg(cohort(name))
                         and agg(cohort(name),"cagr")>=agg(base,"cagr")-.01])[:2]
        write(output/"extension-plan.json",extended)
        launch([(name,seed,fold,(LONG,)) for name in extended for seed in SEEDS for fold in names],"C extend")
        actual_long = [name for name in extended if len(cohort(name,LONG,folds=names))==9]
        chosen = {name:(LONG if name in actual_long and agg(cohort(name,LONG))>=agg(cohort(name))+.05
                        and agg(cohort(name,LONG),"cagr")>=agg(cohort(name),"cagr")-.01 else MID) for name in confirmed}
        benchmarks = read(V2/"results.json")["benchmarks"]
        checks = {name:{str(b):gate(rows,benchmarks,name,b) for b in ((MID,LONG) if name in actual_long else (MID,))}
                  for name in confirmed}
        gated = [name for name in confirmed if all(checks[name][str(chosen[name])].values())]
        extra = {}
        for name in gated:
            budget = chosen[name]
            launch([(key,seed,fold,(budget,)) for key in (name,"Control") for seed in EXTRA_SEEDS for fold in names],"C extra seeds")
            group = cohort(name,budget,EXTRA_SEEDS,names)
            peer = cohort("Control",budget,EXTRA_SEEDS,names)
            extra[name] = {"paired":len(group)==len(peer)==6,"sharpe_delta":agg(group)-agg(peer)}
        promoted = [name for name in gated if extra[name]["paired"] and extra[name]["sharpe_delta"]>=0]
        best = rank(confirmed)[0] if confirmed else None
        write(output/"selection.json",{"confirmed":confirmed,"leader":best,"extended":actual_long,"chosen":chosen,
                                       "extra":extra,"promoted":promoted,"checks":checks,"combination":combo,
                                       "wall_seconds":time()-started})
    after = protection()
    if after != read(before):
        raise ValueError("A protected artifact changed")
    write(output/"after.json",after)
    print("Completed",len(rows),"checkpoints and",len(state["failures"]),"failures",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/".lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(OUTPUT,args.workers)

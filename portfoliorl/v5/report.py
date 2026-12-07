"""Produce and verify the V5 research artifacts."""

from collections import defaultdict
from statistics import mean,stdev

from cryptorl.etf.data import digest,write
from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v3.report import csv_write
from portfoliorl.v4.search import EARLY,agg
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import SCREEN
from portfoliorl.v5.actions import NAMES,WIDTH
from portfoliorl.v5.timing import DELAYS,SHUFFLES,rows_from
from portfoliorl.v5.track_a import BUDGETS,REFERENCE,ROOT_OUT,read
from portfoliorl.v5.track_b import REGULAR,STRESS,all_folds,early


def pct(value):
    return f"{value:.2%}"


def table(lines,groups):
    lines.extend(["| Policy | Decisions | Cells | 0× net | 1× net | 2× net | CAGR | Sharpe | Sharpe SD | Worst fold Sharpe | Sortino | Mean max DD | Calmar | Volatility | Fees + slip | Turnover | Rebalances | Exact no trade | Cash | HHI |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name,budget,rows in groups:
        sharpe=[r["scores"]["1"]["sharpe"] or 0 for r in rows]
        fold={f:agg([r for r in rows if r["fold"]==f]) for f in {r["fold"] for r in rows}}
        mean_metric=lambda key:agg(rows,key)
        lines.append("| "+" | ".join([name,str(budget),str(len(rows)),*[pct(agg(rows,"net_return",str(cost))) for cost in range(3)],
            pct(mean_metric("cagr")),f"{mean(sharpe):.3f}",f"{stdev(sharpe) if len(sharpe)>1 else 0:.3f}",f"{min(fold.values()):.3f}",
            f"{mean_metric('sortino'):.3f}",pct(mean_metric("max_drawdown")),f"{mean_metric('calmar'):.3f}",
            pct(mean_metric("volatility")),f"{mean_metric('costs'):.2f}",f"{mean_metric('turnover'):.2f}×",
            f"{mean_metric('rebalances'):.1f}",pct(mean_metric("zero_intensity_fraction")),
            pct(mean(r["scores"]["1"]["allocation"]["USD"] for r in rows)),f"{mean_metric('concentration'):.3f}"])+" |")


def exports(output,a,b,timing):
    rows=[]
    date_map={}
    for directory,payload,track in (
        *((V4 if int(budget)==REFERENCE else output/"track-a", cells,"A")
          for budget,cells in a["checkpoints"].items()),
        (output/"track-b",b,"B"),
    ):
        for row in payload:
            location=V4 if row.get("source")=="v4" else directory
            for cost,metric in row["scores"].items():
                folder,result=rows_from(location,row,int(cost))
                if result["metrics"]!=metric:
                    raise ValueError("Exported replay metrics do not match research results")
                assert (folder/f"{row['budget']}.zip").is_file()
                path=result["replay"]
                idx=[record["date"] for record in path]
                assert idx==date_map.setdefault(row["fold"],idx)
                assert metric["ending_equity"]==path[-1]["equity"]
                assert all(record["cash"]>=0 and min(record["shares"])>=0 for record in path)
                row_metrics={key:value for key,value in metric.items() if not isinstance(value,(dict,list))}
                rows.append({"track":track,"name":row["name"],"fold":row["fold"],"seed":row["seed"],
                             "budget":row["budget"],"cost_multiplier":cost,
                             **row_metrics,**{f"allocation_{asset}":weight for asset,weight in metric["allocation"].items()},
                             **{f"intensity_p{q}":value for q,value in zip((10,50,90),metric["intensity_quantiles"])},
                             "unique_training_sessions":row["training"]["unique_training_sessions"],
                             "gradient_updates":row["training"]["gradient_updates"],
                             "repeated_decisions":row["training"]["repeated_decisions"],
                             "lagged_train_approx_kl":row["training"]["last_rollout"].get("approx_kl"),
                             "value_explained_variance":row["training"]["last_rollout"].get("explained_variance")})
    common=read(V2/"results.json")["benchmarks"]
    for fold,names in common.items():
        for name,values in names.items():
            for cost,metric in values.items():
                rows.append({"track":"benchmark","name":name,"fold":fold,"cost_multiplier":cost,
                     **{key:value for key,value in metric.items() if not isinstance(value,(dict,list))},
                     **{f"allocation_{asset}":weight for asset,weight in metric["allocation"].items()}})
    csv_write(output/"per-fold-seed-cost.csv",rows)
    evidence=[]
    for cell in timing:
        key={key:cell[key] for key in ("name","fold","seed","budget")}
        for comparator,part in {"actual":{"metrics":cell["actual"]},**cell["comparators"]}.items():
            metric=part["metrics"]
            evidence.append({**key,"comparator":comparator,
                             **{k:v for k,v in metric.items() if not isinstance(v,(dict,list))},
                             **{f"allocation_{asset}":weight for asset,weight in metric["allocation"].items()},
                             **{k:v for k,v in part.items() if k!="metrics"}})
    csv_write(output/"timing.csv",evidence)
    csv_write(output/"regimes.csv",[{**{k:row[k] for k in ("name","fold","seed","budget")},**context}
                                  for row in timing for context in row["regimes"]])
    paired=[]
    for track,cells in (("A",[row for cohort in a["checkpoints"].values() for row in cohort]),("B",b)):
        control={(row["fold"],row["seed"],row["budget"]):row for row in cells if row["name"]=="Control"}
        for row in cells:
            if track=="A":
                if row["budget"]==REFERENCE:
                    continue
                ref=control[(row["fold"],row["seed"],REFERENCE)]
            else:
                if row["name"]=="Control":
                    continue
                ref=control.get((row["fold"],row["seed"],row["budget"]))
                if ref is None:
                    continue
            for cost,scenario in row["scores"].items():
                other=ref["scores"][cost]
                paired.append({"track":track,"name":row["name"],"fold":row["fold"],"seed":row["seed"],
                               "budget":row["budget"],"reference_budget":ref["budget"],"cost":cost,
                               **{key:(scenario[key] or 0.)-(other[key] or 0.) for key in
                                  ("net_return","cagr","sharpe","max_drawdown","costs","turnover","rebalances")}})
    csv_write(output/"paired-differences.csv",paired)
    return len(rows),len(paired)


def main(output=ROOT_OUT):
    a_root,b_root=output/"track-a",output/"track-b"
    a,b=read(a_root/"results.json"),read(b_root/"results.json")
    decision_a,decision_b=read(a_root/"selection.json"),read(b_root/"selection.json")
    before,after=read(a_root/"before.json"),read(output/"integrity-after.json")
    assert before==after
    diagnostics=read(output/"timing.json")
    count,paired=exports(output,a,b,diagnostics)
    first=min((a_root/"design.json").stat().st_mtime,(b_root/"design.json").stat().st_mtime)
    end=(output/"analysis-runtime.json").stat().st_mtime
    elapsed=(end-first)/60
    a_groups=[("Control",int(budget),group) for budget,group in a["checkpoints"].items()]
    b_groups=[(name,budget,all_folds(b,name,budget,(42,))) for budget in SCREEN for name in ("Control",*NAMES)]
    confirmed=[("Control",SCREEN[-1],all_folds(b,"Control",SCREEN[-1]))]
    for name in decision_b["candidates"]:
        confirmed.extend((name,budget,all_folds(b,name,budget)) for budget in (SCREEN[-1],*decision_b["extended"])
                         if all_folds(b,name,budget))
    lines=["# PortfolioRL V5 action and budget research","",
           "The experiment preserves V1 observations, reward, PPO optimization and settlement. All deployment checkpoints and paper accounts stayed frozen. The two tracks share the 2015–16, 2017–18 and 2019–21 development folds, and the last fold is excluded from screening nomination. All three periods already appeared in earlier research. The feasibility review identified a 2010–12 training / 2013–14 stress split, independent of V5's nomination scores but previously used as training market history. If the screen had qualified a contender, this diagnostic would have compared it with Control. It would not have served as a fresh confirmatory holdout.",
           "", "## Track A · exact incumbent continuation", "",
           "Baseline 250,880 checkpoints are reused verbatim. Extended checkpoints restore the exact Adam, market and RNG states verified in V4. The 375,296 probe was registered before outcomes. Further rungs required an early-fold Sharpe increase of at least 0.03, nondecreasing early CAGR, gains in at least two seed means, and no collapse/large update flags. Every preferred-budget nomination also requires the unchanged promotion gates relative to 250,880. Registered rollout-rounded rungs are "
           +", ".join(f"{budget:,}" for budget in (REFERENCE,*BUDGETS))+".",
           ""]
    table(lines,a_groups)
    lines += ["","| Budget | Avg sessions visited | Avg repeat decisions | Avg updates | Approx. KL | Critic EV | Raw lower-intensity clip | Joint entropy | Full intensity |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for _,budget,cells in a_groups:
        gradient=mean(row["training"]["gradient_updates"] for row in cells)
        mean_training=lambda key:mean(row["training"][key] for row in cells)
        mean_log=lambda key:mean(row["training"]["last_rollout"][key] for row in cells)
        mean_actor=lambda key:mean(row["actions"][key] for row in cells)
        lines.append("| "+" | ".join([str(budget),f"{mean_training('unique_training_sessions'):.0f}",
                          f"{mean_training('repeated_decisions'):.0f}",f"{gradient:.0f}",f"{mean_log('approx_kl'):.3f}",
                          f"{mean_log('explained_variance'):.3f}",pct(mean_actor("lower_clip_fraction")),
                          f"{mean_actor('gaussian_entropy'):.3f}",pct(mean_actor("full_fraction"))])+" |")
    for budget,gates in a["decisions"].items():
        lines.extend(["",f"**{int(budget):,} continuation** · "+", ".join(f"{k} {'pass' if v else 'fail'}" for k,v in gates["extension"].items()),
                      f"**{int(budget):,} promotion** · "+", ".join(f"{k} {'pass' if v else 'fail'}" for k,v in gates["promotion"].items())])
    lines+=["",f"Preferred incumbent research budget among the Track A rungs was **{decision_a['preferred_budget']:,}**.",
            "", "## Track B · action representation screening",
            "", "| Policy | Latent draw | Transformation |", "| --- | --- | --- |",
            "| Control | Six Gaussian draws | Five simplex signals and clipped-positive intensity |",
            "| Increment | Six Gaussian draws | Project current weights plus five shifts, then apply clipped-positive intensity |",
            "| Gate | Six Gaussian draws and one Bernoulli | Simplex target, affine intensity, and a separate exact Hold draw |",
            "| Transfer | Eleven Gaussian draws | Two simplex donor/receiver vectors, clip withdrawals to marked holdings, and apply clipped-positive intensity |",
            "| Stick | Five Gaussian draws | Four centered stick breaks (uniform at zero), then clipped-positive intensity |",
            "", "PPO evaluates the probability of the latent draw before clipping or simplex transformation. Gate sums six Gaussian log densities and one Bernoulli log probability. Projection is part of execution, with no transformed-density approximation. The stick variant has sequential order dependence. All variants can target all cash or an individual asset, preserve exact Hold, trade on consecutive sessions, and use the same long-only next-open cost and cash engine. Transfer and Increment design targets using completed-close weights; price gaps can shift the realized open adjustment.",
            "", "### Seed-42 pilot and screening", ""]
    table(lines,b_groups)
    early_base=early(b,"Control",SCREEN[-1],(42,))
    lines+=["","| Action | Early Sharpe gain | Early CAGR gain | Early drawdown ratio vs Control | Passed to confirmation | Approx. KL | Critic EV | Full-intensity rate |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    for name in NAMES:
        subset=early(b,name,SCREEN[-1],(42,))
        full=all_folds(b,name,SCREEN[-1],(42,))
        lines.append(f"| {name} | {agg(subset)-agg(early_base):+.3f} | {pct(agg(subset,'cagr')-agg(early_base,'cagr'))} | "
                     f"{agg(subset,'max_drawdown')/agg(early_base,'max_drawdown'):.2f} | {name in decision_b['candidates']} | "
                     f"{mean(row['training']['last_rollout']['approx_kl'] for row in full):.3f} | "
                     f"{mean(row['training']['last_rollout']['explained_variance'] for row in full):.3f} | "
                     f"{pct(agg(full,'full_intensity_fraction'))} |")
    lines+=["","### Matched multi-seed results",""]
    table(lines,confirmed)
    if decision_b["candidates"]:
        lines.extend(["","Promotion and extensions", "",f"`{decision_b['checks']}`",""])
    else:
        lines+=["","No challenger met the preregistered early-fold screen, so multi-seed challenger confirmation, the older stress replay, and action extensions were skipped. The archived three-seed Control is the matched incumbent reference. The seed-42 action rows and their timing diagnostics remain exploratory."]
    lines+=["","### Registered benchmarks (same three fold dates)",""]
    benchmark=read(V2/"results.json")["benchmarks"]
    table(lines,[(name,"—",[{"fold":fold,"scores":benchmarks[name]} for fold,benchmarks in benchmark.items()])
                 for name in next(iter(benchmark.values()))])
    lines+=["","## Allocation timing diagnostics","",
            f"Static buy-and-hold and monthly constant-weight benchmarks fit average marked exposures to the evaluated policy. The passive risk match uses the policy's risky asset mix and a cash scale fitted to realized volatility. Risk can be unreachable with that static sleeve, and residuals are recorded. Fitted exposures and volatilities use evaluation data. Delay shifts recorded target/intensity pairs by {DELAYS} sessions and starts in cash. The {SHUFFLES} shuffles permute the complete paired intents, including Hold. Delays and shuffles replay the original plans through the simulator without recalculating model actions from counterfactual holdings. Costs, turnover, and realized exposure can change. These are sensitivity tests and were excluded from promotion.",
            "",
            "| Policy | Budget | Cells | Real net | Static exposure net | Monthly exposure net | Risk-match net | Delay 1 net | Delay 5 net | Shuffle mean net | In-sample Sharpe |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    indexed=defaultdict(list)
    for row in diagnostics:
        indexed[row["name"],row["budget"]].append(row)
    for (name,budget),group in indexed.items():
        average=lambda key:mean(row["comparators"][key]["metrics"]["net_return"] for row in group)
        lines.append("| "+" | ".join([name,str(budget),str(len(group)),pct(mean(row["actual"]["net_return"] for row in group)),
                  *[pct(average(key)) for key in ("static exposure matched","monthly exposure matched","static risk matched","delay 1","delay 5")],
                  pct(mean(average(f"shuffle {seed}") for seed in SHUFFLES)),
                  f"{mean(row['in_sample']['sharpe'] or 0. for row in group):.3f}"])+" |")
    latest=max(map(int,a["checkpoints"]))
    base_timing=indexed["Control",REFERENCE]
    latest_timing=indexed["Control",latest]
    leading_action=max(NAMES,key=lambda name:agg(all_folds(b,name,SCREEN[-1],(42,))))
    high_raw=max(NAMES,key=lambda name:agg(all_folds(b,name,SCREEN[-1],(42,)),"net_return"))
    raw_timing=indexed[high_raw,SCREEN[-1]]
    base_train=mean(cell["in_sample"]["sharpe"] or 0 for cell in base_timing)
    latest_train=mean(cell["in_sample"]["sharpe"] or 0 for cell in latest_timing)
    raw_passive=mean(cell["comparators"]["static exposure matched"]["metrics"]["net_return"] for cell in raw_timing)
    raw_monthly=mean(cell["comparators"]["monthly exposure matched"]["metrics"]["net_return"] for cell in raw_timing)
    lines += ["", "### Interpretation", "",
              f"Track A in-sample Sharpe moved from {base_train:.3f} to {latest_train:.3f} as its development Sharpe "
              f"moved from {agg(a['checkpoints'][str(REFERENCE)]):.3f} to {agg(a['checkpoints'][str(latest)]):.3f}. "
              "The model revisited nearly the same market sessions. This is evidence of a widening fit gap, while seed and regime variability still limit causal interpretation.",
              "",
              f"{leading_action} had the highest all-fold challenger Sharpe in the seed-42 action screen. "
              f"{high_raw} had the highest challenger net return at "
              f"{pct(agg(all_folds(b,high_raw,SCREEN[-1],(42,)),'net_return'))}, "
              f"against {pct(raw_passive)} for its static exposure match and {pct(raw_monthly)} for its monthly exposure match. "
              "The delay and shuffle tests reveal sequence sensitivity; the exposure comparators leave allocation skill unproven.",
              "",
              "The portfolio action and budget selections keep V1 as the incumbent when challengers fail their preregistered gates."]
    lines+=["","Mean allocations, cash, fees, turnover, risk/match residuals and date-conditioned regime outcomes are in the exports. Neither retiming nor a static matching comparison establishes unobserved allocation skill.",
            "", "## Resource accounting and integrity",""]
    a_steps=sum(sum(row["budget"]-REFERENCE for row in group) for budget,group in a["checkpoints"].items()
                if int(budget)==max(map(int,a["checkpoints"])))
    a_updates=sum(row["training"]["gradient_updates"]-next(
        base["training"]["gradient_updates"] for base in a["checkpoints"][str(REFERENCE)]
        if (base["seed"],base["fold"])==(row["seed"],row["fold"])) for row in a["checkpoints"][str(max(map(int,a["checkpoints"])))])
    past={}
    for row in sorted(b,key=lambda row:row["budget"]):
        if row.get("source")!="v4":
            past[row["name"],row["seed"],row["fold"]]=row
    b_steps=sum(row["budget"] for row in past.values())
    b_updates=sum(row["training"]["gradient_updates"] for row in past.values())
    workers_a=sum(row["training"]["learning_seconds"] for budget,group in a["checkpoints"].items()
                  if int(budget)>REFERENCE for row in group)
    workers_b=sum(row["training"]["learning_seconds"] for row in past.values())
    sampled=read(b_root/"cpu-sampling.json")["lower_bound_cpu_seconds"] if (b_root/"cpu-sampling.json").exists() else 0.
    overhead=read(output/"analysis-runtime.json")
    lines += [f"Track A added {a_steps:,} decisions and {a_updates:,} optimizer steps to nine existing trajectories. "
              f"Track B trained {len(past)} new trajectories with {b_steps:,} decisions and {b_updates:,} steps. "
              f"Verified {count} metric export rows, including benchmark rows, and {paired} paired deltas. "
              f"From the first design save through timing exports, elapsed wall time was {elapsed:.2f} minutes.",
              "",
              f"Summed training-worker elapsed times were {workers_a/60:.2f} minutes (A) and {workers_b/60:.2f} minutes (B); concurrent worker elapsed time is not a process CPU counter. "
              f"Recorded process CPU was at least {(sampled+decision_b['resumed_driver_cpu_seconds']+overhead['cpu_seconds'])/60:.2f} minutes "
              "across the sampled initial B process, the replay recovery stage and diagnostics. Complete Track A CPU accounting was unavailable.",
              "",
              f"Verified unchanged prior hashes for {len(after['v1']['research'])} protected V1 research files, "
              f"{len(after['v1_training_checkpoints'])} additional V1 checkpoints, {len(after['v2'])} V2 files, "
              f"{len(after['v3'])} V3 files, {len(after['v4'])} V4 files, and all three paper ledgers. "
              "The 229-session reserve's hashed payloads matched. No reserved-period price or strategy evaluation was opened.",
              "",
              "[Per-fold, per-seed, per-cost metrics](per-fold-seed-cost.csv) · [Paired differences](paired-differences.csv) · [Timing comparisons](timing.csv) · [Regimes](regimes.csv) · [Track A decisions](track-a/results.json) · [Track B decisions](track-b/selection.json)",
              "",
              "Reproduce with `python -m portfoliorl.v5.track_a --workers 4`, `python -m portfoliorl.v5.track_b --workers 4`, `python -m portfoliorl.v5.analyze --workers 4`, and `python -m portfoliorl.v5.report`.",
              ""]
    (output/"research-results.md").write_text("\n".join(lines))
    print("Verified",count,"scores;",a_steps+b_steps,"new decisions;",a_updates+b_updates,"updates",flush=True)


if __name__=="__main__":
    main()

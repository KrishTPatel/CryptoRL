"""Build the audited financial and training-exposure report for V7."""
from collections import Counter, defaultdict
from statistics import mean, stdev

import numpy as np

from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v3.report import csv_write
from portfoliorl.v4.search import EARLY, agg, selected_rows
from portfoliorl.v6.report import export, pct, table
from portfoliorl.v6.study import OUTPUT as V6
from portfoliorl.v7.environment import REGIMES, regimes
from portfoliorl.v7.study import MID, OUTPUT, read
from portfoliorl.v7.training import BUDGETS, LONG, fold_map

MONEY = ("sharpe","net_return","cagr","max_drawdown","volatility","turnover","costs")


def avg_score(rows,key):
    return mean(row[key] or 0. for row in rows)


def report(output=OUTPUT):
    state = read(output/"results.json")
    rows = state["rows"]
    decision = read(output/"selection.json")
    design = read(output/"design.json")
    history = read(output/"historical-audit.json")
    data = read(output/"data/provenance.json")
    diagnostics = read(output/"diagnostics.json")
    benchmarks = read(V2/"results.json")["benchmarks"]
    audit = read(V6/"architecture-audit.json")
    before,after = (read(output/f"{key}.json") for key in ("before","after"))
    if before!=after:
        raise ValueError("Protected artifact hashes differ")
    n_checks,n_pairs = export(output,rows,audit,benchmarks,diagnostics)
    folds = tuple(history)
    def cohort(name,budget=MID,seeds=SEEDS,periods=folds):
        return selected_rows(rows,name,budget,periods,seeds)
    lines = ["# PortfolioRL V7 training diversity","",
             "The study holds fixed the V1 50 inputs, 64×64 actor and critic, action projection, turnover penalty, PPO settings, close-to-next-open execution, and all three development calendars. Each development replay uses the original basket, all-cash initial equity and 0×, 1× or 2× standard costs. Expanded history refits the same 40 market-feature moments on expanded training bars and applies them to the unchanged real evaluation feature stream.",
             "", "## Historical audit and branch feasibility", "",
             "2010–2014 was used as training in prior experiments, 2015–2021 repeatedly informed model selection, and 2022–2025 was consumed by V1. The 2019–2021 fold was excluded from V7 nominations and budget choices. The added pre-2010 period is used for training. No independent permitted confirmation period was available, so the results remain exploratory.",
             "", "| Fold | Frozen training dates | Market sessions | Eligible decision dates | Expanded eligible decision dates | Evaluation sessions |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for fold,row in history.items():
        lines.append(f"| {fold} | {row['train_first']} – {row['train_last']} | {row['train_sessions']:,} | "
                     f"{row['eligible_decisions']:,} | {row.get('expanded',{}).get('eligible_decisions','—')} | {row['eval_sessions']} |")
    earlier = data["datasets"]["earlier"]
    aux = data["datasets"]["auxiliary"]
    if "rows" in earlier:
        lines += ["",f"Yahoo Finance chart bars supplied {earlier['rows']:,} additional actual sessions from {earlier['first']} to {earlier['last']}. "
                  "Adjusted OHLC applies the provider’s split and distribution factors consistently with the frozen archive. The expected XNYS sessions, finite OHLCV and candle relationships were checked. Historical vendor adjustment applies to price units and the environment continues to use fractional share accounting. No proxy or reconstructed pre-inception bars were used.",
                  "",
                  "| ETF | Issuer inception | Overlap sessions | Maximum overlap OHLC difference | Provider events in download |",
                  "| --- | --- | ---: | ---: | --- |"]
        issuers = {"SPY":"https://www.ssga.com/us/en/institutional/etfs/state-street-spdr-sp-500-etf-trust-spy",
                   "QQQ":"https://www.invesco.com/us/en/financial-products/etfs/invesco-qqq-trust-series-1.html",
                   "TLT":"https://www.ishares.com/us/literature/fact-sheet/tlt-ishares-20-year-treasury-bond-etf-fund-fact-sheet-en-us.pdf",
                   "GLD":"https://www.spdrgoldshares.com/usa/gld/"}
        for symbol,row in earlier["sources"].items():
            lines.append(f"| {symbol} | {data['inception'][symbol]} | {row['overlap_sessions']} | "
                         f"{row['max_relative_ohlc_error']:.7%} | {row['actions']} |")
        lines += [""," · ".join(f"[{symbol} issuer]({url})" for symbol,url in issuers.items())]
    else:
        lines += ["",f"Earlier archive unavailable. {earlier['error']}"]
    if "rows" in aux:
        lines += ["",f"The auxiliary VTI, IWF, EDV and IAU basket covers {aux['rows']:,} validated sessions from {aux['first']} to {aux['last']}, truncated separately before each fold. EDV had 18 zero-volume bars in the attempted 2008 window. The full auxiliary series starts in 2009, after those gaps. EDV uses Treasury STRIPS and differs in duration from TLT. IWF is a broad US large-cap growth ETF and differs from Nasdaq-100 QQQ.",
                  "", "| Fold | Auxiliary eligible decision dates | Same-date daily return correlations by role (VTI/SPY, IWF/QQQ, EDV/TLT, IAU/GLD) |",
                  "| --- | ---: | --- |"]
        for fold,row in history.items():
            lines.append(f"| {fold} | {row['auxiliary']['eligible_decisions']:,} | "
                         +" / ".join(f"{value:.3f}" for value in row["auxiliary"]["slot_return_correlations"])+" |")
    else:
        lines += ["",f"The auxiliary transfer branch was infeasible. {aux['error']}"]
    lines += ["","The audit JSON includes asset and volatility distributions, cross-asset dependence, trend and volatility regimes, eligible starting dates, expected episode overlap, and natural and reweighted sampling probabilities. All folds contain one contiguous original trading calendar. This calendar spans distinct market regimes, which are not treated as independent samples.",
              "", "## Training interventions and synthetic path validation","",
              "Episode sampling uses contiguous 63-, 126-, 252- and 504-decision windows and a uniform mixture of those lengths. Preset and Dirichlet portfolios begin at the same $10,000 marked equity with opening basis equal to marked value. Regime sampling uses trailing 20-session asset returns and expanding median volatility, with capped inverse-frequency episode-start weights. Cost ranges are uniform multipliers of 0.75–1.25 and 0.5–1.5 of standard fee and slippage, drawn once per episode. The policy observes the original realized-cost features and receives no regime, basket, or cost label.",
              "",
              "Synthetic bars sample aligned overnight and intraday open/high/low/close and volume observations in moving blocks of 20, 60 and 126 sessions. Re-chaining opens and closes preserves candle geometry and empirical jumps. Each path is built before recomputing the 40 causal market features. Synthetic and auxiliary variants share the original real-only fold normalizer. The fixed pool of 48 paths per fold and block introduces familiar blocks in new sequences; its dates do not count as independently observed real sessions.",
              "", "| Fold | Block | OHLCV and causal feature checks | Largest correlation error | Median drawdown ratio |",
              "| --- | ---: | --- | ---: | ---: |"]
    for name,item in history.items():
        for block,check in item["synthetic"].items():
            lines.append(f"| {name} | {block} | {'pass' if check['passes'] else 'rejected'} | "
                         f"{check['maximum_correlation_error']:.3f} | {check['drawdown_ratio']:.3f} |")
    lines += ["","## Pilot and seed-42 financial screening",""]
    feasible = read(output/"pilot-selection.json")
    lines += [f"{len(feasible)} alternatives completed feasible first-fold pilots at 25,600 decisions. "
              f"Excluded before pilot: {', '.join(design['excluded']) or 'none'}.",
              ""]
    table(lines,[(name,budget,cohort(name,budget,(42,))) for name in (*design["grid"],*decision["combination"])
                 for budget in BUDGETS if cohort(name,budget,(42,))])
    lines += ["","## Matched confirmation",""]
    table(lines,[(name,budget,cohort(name,budget)) for name in ("Control",*decision["confirmed"])
                 for budget in (*BUDGETS,LONG) if len(cohort(name,budget))==9])
    lines += ["","| Configuration | Chosen decisions | Sharpe by seed | Seed SD | Fold SD | Fold Sharpe deltas vs Control |",
              "| --- | ---: | --- | ---: | ---: | --- |"]
    for name in ("Control",*decision["confirmed"]):
        budget = decision["chosen"].get(name,MID)
        seeds = [agg(cohort(name,budget,(seed,))) for seed in SEEDS]
        slices = [agg(cohort(name,budget,periods=(fold,))) for fold in folds]
        diffs = [value-agg(cohort("Control",budget,periods=(fold,))) for value,fold in zip(slices,folds)]
        lines.append(f"| {name} | {budget:,} | "+" / ".join(f"{value:.3f}" for value in seeds)+
                     f" | {stdev(seeds):.3f} | {stdev(slices):.3f} | "+" / ".join(f"{value:+.3f}" for value in diffs)+" |")
    combo = read(output/"combination-plan.json")
    lines += ["",f"First-ranked confirmed configuration on the early folds at 100,352 decisions is **{decision['leader'] or 'none'}**.",
              f"Targeted combination registration: {combo}.",
              f"Preferred research configuration: **{', '.join(decision['promoted']) if decision['promoted'] else 'V1 at 250,880 decisions'}**.",
              "", "| Candidate | Budget | Unchanged promotion criteria", "| --- | ---: | --- |"]
    for name,gates in decision["checks"].items():
        for budget,values in gates.items():
            lines.append(f"| {name} | {budget} | "+", ".join(f"{key} {'pass' if result else 'fail'}" for key,result in values.items())+" |")
    lines += ["","| Policy at chosen budget | SPY | QQQ | TLT | GLD | Cash | Falling-market mean cash | Falling-market mean daily return |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in ("Control",*decision["confirmed"]):
        scores = [row["scores"]["1"] for row in cohort(name,decision["chosen"].get(name,MID))]
        falling = [score["regimes"]["falling"] for score in scores]
        values = [mean(score["allocation"][key] for score in scores) for key in ("SPY","QQQ","TLT","GLD","USD")]
        values.extend(mean(row[key] for row in falling if row[key] is not None) for key in ("mean_cash","mean_daily_return"))
        lines.append(f"| {name} | "+" | ".join(pct(value) for value in values)+" |")
    lines += ["","## Actual market exposure","",
              "| Configuration at 100,352, seed 42 | Mean unique real dates | Repeated real decisions | Pre-2010 decisions | Synthetic decisions | Auxiliary decisions | Original basket decisions |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    experience, frequencies, episode_rows, execution = [], [], [], []
    last_budgets = {}
    for row in rows:
        trajectory = row["name"],row["fold"],row["seed"]
        last_budgets[trajectory] = max(row["budget"],last_budgets.get(trajectory,0))
    control_labels = {name:dict(zip((str(day.date()) for day in fold.train.index),
                                   (REGIMES[i] for i in regimes(fold.train)))) for name,fold in fold_map().items()}
    for row in rows:
        train = row["training"]
        cell = {key:row[key] for key in ("name","fold","seed","budget")}
        record = {**cell,**{key:train[key] for key in ("unique_training_sessions","repeated_decisions","gradient_updates")},
                  **{key:train.get(key,0) for key in ("pre2010_decisions","synthetic_decisions","auxiliary_basket_decisions",
                                                       "unique_auxiliary_sessions")},
                  "original_basket_decisions":train.get("original_basket_decisions",row["budget"])}
        visits = train["session_visits"]
        episodes = [event for event in train.get("episode_log",[]) if event["start_at_decision"]<row["budget"]]
        if not episodes and row.get("source")=="v4":
            rng = np.random.default_rng(row["seed"])
            from portfoliorl.v2.features import WARMUP
            index = fold_map()[row["fold"]].train.index
            starts = rng.integers(WARMUP,len(index)-252,size=(row["budget"]+251)//252)
            reconstructed = Counter()
            for j,start in enumerate(starts):
                days = min(252,row["budget"]-j*252)
                reconstructed.update(str(x.date()) for x in index[start:start+days])
                episodes.append({"first":str(index[start].date()),"length":252,"start_at_decision":j*252,
                                 "path":"original","cost":1.,"weights":[0,0,0,0,1],
                                 "regime":control_labels[row["fold"]][str(index[start].date())]})
            if dict(reconstructed)!=visits:
                raise ValueError("Archived Control session counts differ from reconstructed episode starts")
        counts = Counter(event["length"] for event in episodes)
        record.update(episodes_started=len(episodes),episode_lengths=str(dict(sorted(counts.items()))),
                      first_episode_start=min(event["first"] for event in episodes),
                      last_episode_start=max(event["first"] for event in episodes),
                      max_single_path_session_visits=max(visits.values()),
                      actual_exact_no_trade_fraction=1-row["scores"]["1"]["rebalances"]/history[row["fold"]]["eval_sessions"])
        regime_counts = train.get("regime_visits")
        if regime_counts is None:
            regime_counts = Counter()
            for day,count in visits.items():
                regime_counts[control_labels[row["fold"]][day]] += count
        record.update({f"training_visits_{label}":regime_counts.get(label,0) for label in REGIMES})
        experience.append(record)
        frequencies.extend({**cell,"visit_key":k,"visits":v} for k,v in visits.items())
        if row["budget"]==last_budgets[row["name"],row["fold"],row["seed"]]:
            episode_rows.extend({**cell,**event} for event in episodes)
        for cost,metrics in row["scores"].items():
            execution.append({**cell,"cost":cost,
                              "no_fill_fraction":1-metrics["rebalances"]/history[row["fold"]]["eval_sessions"],
                              "exact_hold_signal_fraction":metrics["zero_intensity_fraction"],
                              "rebalance_intensity_p10":metrics["intensity_quantiles"][0],
                              "rebalance_intensity_p50":metrics["intensity_quantiles"][1],
                              "rebalance_intensity_p90":metrics["intensity_quantiles"][2]})
    csv_write(output/"training-exposure.csv",experience)
    csv_write(output/"training-episodes.csv",episode_rows)
    csv_write(output/"execution-diagnostics.csv",execution)
    import gzip
    import csv
    with gzip.open(output/"training-session-frequency.csv.gz","wt",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(frequencies[0]))
        writer.writeheader()
        writer.writerows(frequencies)
    for name in (*design["grid"],*decision["combination"]):
        group = [r for r in experience if r["name"]==name and r["budget"]==MID and r["seed"]==42]
        if group:
            values = [mean(r[key] for r in group) for key in ("unique_training_sessions","repeated_decisions","pre2010_decisions",
                       "synthetic_decisions","auxiliary_basket_decisions","original_basket_decisions")]
            lines.append(f"| {name} | "+" | ".join(f"{v:,.0f}" for v in values)+" |")
    lines += ["","### Realized training regime mix at seed 42","",
              "| Policy | "+" | ".join(REGIMES)+" |","| --- |"+" ---: |"*len(REGIMES)]
    for name in ("Control","RegimeModerate","RegimeBalanced"):
        group = [row for row in experience if row["name"]==name and row["budget"]==MID and row["seed"]==42]
        if group:
            lines.append(f"| {name} | "+" | ".join(
                pct(mean(row[f"training_visits_{label}"]/MID for row in group)) for label in REGIMES)+" |")
    if "Extended" in design["grid"]:
        lines += ["","### Approximately matched archive passes","",
                  "| Fold | Control decisions | Expanded decisions nearest by decisions per eligible day | Control / expanded passes | Control / expanded Sharpe |",
                  "| --- | ---: | ---: | --- | --- |"]
        for fold,item in history.items():
            old,new = item["eligible_decisions"],item["expanded"]["eligible_decisions"]
            for budget in (BUDGETS[0],BUDGETS[1]):
                match = min(BUDGETS,key=lambda b:abs(b/new-budget/old))
                a,b = cohort("Control",budget,(42,),(fold,)),cohort("Extended",match,(42,),(fold,))
                if a and b:
                    lines.append(f"| {fold} | {budget:,} | {match:,} | {budget/old:.1f} / {match/new:.1f} | {agg(a):.3f} / {agg(b):.3f} |")
    lines += ["","The financial tables use zero requested intensity in the No trade column. The execution export also reports the distinct fraction with no realized fill.",
              "", "## Generalization and timing replays","",
              "| Policy | Budget | Cells | In-sample Sharpe | Dev Sharpe | Sharpe gap | In-sample CAGR | Dev CAGR | CAGR gap |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    by = defaultdict(list)
    for row in diagnostics:
        by[row["name"],row["budget"]].append(row)
    for (name,budget),group in by.items():
        a,b = ([row[part] for row in group] for part in ("in_sample","original"))
        sa,sb = (avg_score(items,"sharpe") for items in (a,b))
        ca,cb = (avg_score(items,"cagr") for items in (a,b))
        lines.append(f"| {name} | {budget:,} | {len(group)} | {sa:.3f} | {sb:.3f} | {sa-sb:+.3f} | {pct(ca)} | {pct(cb)} | {pct(ca-cb)} |")
    lines += ["","In-sample comparisons use common original-basket history. A separate expanded in-sample replay is available in diagnostics for extended-history configurations. Additional seed-42 replays cover the expanded archive and the strongest unconfirmed early-fold results. Exposure and risk matches are retrospective fits to development replay data. Delay and shuffle interventions can change realized exposure and trading costs.",
              "", "| Policy | Budget | Cells | Strategy | Sharpe | Net return | Turnover | Costs USD | Cash |",
              "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for (name,budget),group in by.items():
        timing = [row for row in group if "timing" in row]
        if not timing:
            continue
        for label in ("model",*timing[0]["timing"]):
            measures = [row["original"] if label=="model" else row["timing"][label]["metrics"] for row in timing]
            values = [avg_score(measures,key) for key in ("sharpe","net_return","turnover","costs")]
            lines.append(f"| {name} | {budget:,} | {len(timing)} | {label} | {values[0]:.3f} | {pct(values[1])} | "
                         f"{values[2]:.2f}× | {values[3]:.2f} | {pct(mean(x['allocation']['USD'] for x in measures))} |")
    lines += ["","### Preset initial holdings stress replay","",
              "This diagnostic uses the same archived checkpoints and date ranges, with preloaded portfolios and zero initial P&L. Official evaluation continues to start entirely in cash.",
              "", "| Policy | Scenario | Mean Sharpe | Mean net return | Mean drawdown |",
              "| --- | --- | ---: | ---: | ---: |"]
    holding = []
    for (name,_),group in by.items():
        initial = [row for row in group if "initial_states" in row]
        if not initial:
            continue
        for key in ("cash",*initial[0]["initial_states"]):
            values = [row["original"] if key=="cash" else row["initial_states"][key] for row in initial]
            for row,score in zip(initial,values):
                holding.append({"name":name,"fold":row["fold"],"seed":row["seed"],"initial":key,
                                **{k:score[k] for k in MONEY}})
            lines.append(f"| {name} | {key} | {avg_score(values,'sharpe'):.3f} | {pct(avg_score(values,'net_return'))} | "
                         f"{pct(avg_score(values,'max_drawdown'))} |")
    csv_write(output/"initial-state-stress.csv",holding)
    lines += ["","### Causal registered benchmarks",""]
    table(lines,[(name,"—",[{"fold":fold,"scores":policies[name]} for fold,policies in benchmarks.items()])
                 for name in next(iter(benchmarks.values()))])
    trained = {}
    for row in sorted(rows,key=lambda row:row["budget"]):
        if row.get("source")!="v4":
            trained[row["name"],row["seed"],row["fold"]] = row
    runtimes = read(output/"diagnostic-runtime.json")
    test_result = read(output/"tests.json") if (output/"tests.json").exists() else {}
    local_wall = ((output/"after.json").stat().st_mtime-(output/"before.json").stat().st_mtime+
                  runtimes["wall_seconds"])/60
    lines += ["","## Resource usage and integrity","",
              f"V7 trained {len(trained)} new trajectories over {sum(r['budget'] for r in trained.values()):,} environment decisions "
              f"and {sum(r['training']['gradient_updates'] for r in trained.values()):,} optimizer minibatches. "
              f"Recorded training and evaluation worker CPU totaled {sum(x['cpu_seconds'] for x in state['runtime'])/60:.2f} minutes "
              f"and study wall time was {decision['wall_seconds']/60:.2f} minutes. Diagnostic CPU and wall time were "
              f"{runtimes['cpu_seconds']/60:.2f} and {runtimes['wall_seconds']/60:.2f} minutes. "
              f"Local elapsed experimentation including the historical audit and final hash verification was {local_wall:.2f} minutes.",
              "The pilot launcher was restarted after an auxiliary path hit an observation buffer sized for the original training path. "
              "The active observation buffer now follows the selected path. Completed pilot checkpoints were reused, so the recorded worker CPU omits part of the interrupted launch; the main wall time includes it.",
              "",
              f"Verified {n_checks:,} financial and benchmark rows against replay archives and produced {n_pairs:,} paired comparisons. "
              f"{len(state['failures'])} feasibility or numerical failures were recorded in the runner. "
              f"Automated verification: {test_result.get('summary','see test command results')}. "
              "V1–V6, official paper ledgers, frozen ETF inputs and both sealed reserve digests matched before and after.",
              "",
              "[Financial rows](per-fold-seed-cost.csv) · [Paired differences](paired-deltas.csv) · "
              "[Timing diagnostics](diagnostic-comparisons.csv) · [Historical audit](historical-audit.json) · "
              "[Data provenance](data/provenance.json) · [Training exposure](training-exposure.csv) · "
              "[Session frequencies](training-session-frequency.csv.gz) · [Episode starts](training-episodes.csv) · "
              "[Execution diagnostics](execution-diagnostics.csv) · [Promotion checks](selection.json)",
              ""]
    (output/"research-results.md").write_text("\n".join(lines))
    print("Verified",n_checks,"financial rows,",n_pairs,"paired comparisons and",len(experience),"exposure checkpoints",flush=True)


if __name__ == "__main__":
    report()

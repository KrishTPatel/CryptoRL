"""Financial verification and research exports for the locked V9 study."""
from collections import defaultdict
import gzip
import json
from statistics import mean,stdev

from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v3.report import csv_write
from portfoliorl.v4.search import EARLY,EXTRA_SEEDS,agg,selected_rows
from portfoliorl.v6.report import pct,table
from portfoliorl.v9.diagnostics import archived
from portfoliorl.v9.hybrid import read
from portfoliorl.v9.study import MID,OUTPUT
from portfoliorl.v9.training import BUDGETS,LONG


def export(output,rows,benchmark,prediction,diagnostics):
    metrics = []
    matched = []
    contextual = []
    outcomes = {}
    dates = {}
    for row in rows:
        common = {k:row[k] for k in ("name","algorithm","fold","seed","budget")}
        for cost,expected in row["scores"].items():
            folder,actual = archived(output,row,int(cost))
            if expected!=actual["metrics"] or not (folder/f"{row['budget']}.zip").is_file():
                raise ValueError("Archived policy financial replay does not match results")
            steps = actual["replay"]
            days = [r["date"] for r in steps]
            if days!=dates.setdefault(row["fold"],days) or any(r["cash"]<0 or min(r["shares"])<0 for r in steps):
                raise ValueError("Invalid evaluation dates or long-only accounting")
            if steps[-1]["equity"]!=expected["ending_equity"]:
                raise ValueError("Equity record disagrees with archived metrics")
            record = {**common,"cost_multiplier":cost,"observations":row.get("observations",50),
                      "parameters":row.get("parameters",{}).get("total",15309),
                      **{k:v for k,v in expected.items() if not isinstance(v,(dict,list))},
                      **{f"allocation_{k}":v for k,v in expected["allocation"].items()},
                      **{f"intensity_{k}":v for k,v in zip(("p10","p50","p90"),expected["intensity_quantiles"])},
                      "actual_no_fill_fraction":1-expected["rebalances"]/len(steps),
                      "gradient_updates":row["training"]["gradient_updates"],
                      "unique_training_sessions":row["training"]["unique_training_sessions"],
                      "repeated_training_decisions":row["training"]["repeated_decisions"]}
            metrics.append(record)
            outcomes[row["name"],row["fold"],row["seed"],row["budget"],cost] = expected
    for source,location in ((benchmark,V2),(prediction,output/"predictive-replays")):
        for fold,strategies in source.items():
            for name,scenarios in strategies.items():
                for cost,measures in scenarios.items():
                    file = location/(f"{fold}-benchmark-{name}-cost{cost}.json.gz" if location==V2 else f"{fold}-{name}-cost{cost}.json.gz")
                    with gzip.open(file,"rt") as stream:
                        replay = json.load(stream)
                    if [r["date"] for r in replay["replay"]]!=dates[fold]:
                        raise ValueError("Benchmark dates do not match")
                    metrics.append({"name":name,"fold":fold,"cost_multiplier":cost,
                                    **{k:v for k,v in measures.items() if not isinstance(v,(dict,list))},
                                    **{f"allocation_{k}":v for k,v in measures["allocation"].items()}})
    for row in rows:
        if row.get("source"):
            continue
        name,fold,seed,budget = (row[key] for key in ("name","fold","seed","budget"))
        peer = "Control" if row["algorithm"]=="PPO" else "TQC-Control"
        for cost,expected in row["scores"].items():
            common = {"name":name,"fold":fold,"seed":seed,"budget":budget,"cost_multiplier":cost}
            for baseline,limit,destination in ((peer,budget,matched),("Control",LONG,contextual),("TQC-Control",MID,contextual)):
                other = outcomes.get((baseline,fold,seed,limit,cost))
                if other is not None:
                    destination.append({**common,"reference":baseline,"reference_budget":limit,
                                        **{f"delta_{k}":(expected[k] or 0)-(other[k] or 0) for k in
                                           ("net_return","cagr","sharpe","max_drawdown","costs","turnover","volatility")}})
    comparisons = []
    for row in diagnostics:
        common = {key:row[key] for key in ("name","budget","fold","seed")}
        all_metrics = {"model":{"metrics":row["original"]},"in_sample":{"metrics":row["in_sample"]},
                       **row.get("timing",{}),**row.get("forecast_ablations",{})}
        for name,data in all_metrics.items():
            m = data["metrics"]
            comparisons.append({**common,"diagnostic":name,
                                **{k:v for k,v in m.items() if not isinstance(v,(dict,list))},
                                **{f"allocation_{k}":v for k,v in m["allocation"].items()},
                                **{k:v for k,v in data.items() if k!="metrics"}})
        for condition,summary in row.get("decision_condition",{}).items():
            comparisons.append({**common,"diagnostic":f"conditional forecast · {condition}",**summary})
    csv_write(output/"per-fold-seed-cost.csv",metrics)
    csv_write(output/"paired-algorithm-deltas.csv",matched)
    csv_write(output/"preferred-budget-deltas.csv",contextual)
    csv_write(output/"diagnostic-comparisons.csv",comparisons)
    return len(metrics),len(matched)


def report(output=OUTPUT):
    design = read(output/"design.json")
    decision = read(output/"selection.json")
    state = read(output/"results.json")
    validation = read(output/"predictor-validation.json")
    diagnostics = read(output/"diagnostics.json")
    predictive = read(output/"predictive-benchmarks.json")
    outer = read(output/"outer-predictor-skill.json")
    provenance = read(output/"prediction-manifest.json")
    benchmark = read(V2/"results.json")["benchmarks"]
    if read(output/"before.json")!=read(output/"after.json"):
        raise ValueError("Protected digests differ")
    rows = state["rows"]
    n,p = export(output,rows,benchmark,predictive,diagnostics)
    folds = tuple(design["folds"])
    def group(name,budget=MID,seeds=SEEDS,periods=folds):
        return selected_rows(rows,name,budget,periods,seeds)
    lines = ["# PortfolioRL V9 predictive hybrid study","",
             f"Matched-budget promotion: **{', '.join(decision['promoted']) or 'none'}**. "
             f"Overall research preference: **{decision['overall_preference']}**.",
             "", "## Causal predictive design","",
             "The observation is issued at session t close. The first executable price is session t+1 open. The h-session return label is adjusted close(t+h) / adjusted open(t+1) − 1. Directions are positive returns. Relative returns subtract the contemporaneous four-ETF mean return over the same forward window. Leader probability uses the top asset over 20 sessions. The loss label is 1 when the 20-session return falls below −5%. "
             "Risk is annualized root mean squared log return across h executable post-open marks. It replaces the first close-to-close move with t+1 open-to-close. Downside risk applies the same formula after clipping positive moves to zero.",
             "",
             "Predictors use each ETF’s ten original market features plus trailing 5-, 20- and 60-session log realized volatility, trailing downside risk, distance from a 60-session high, and 20-session momentum acceleration. They receive no portfolio state. Ridge and L2 logistic models compare pooled estimates with four identity indicators against separate per-asset models. Pooled penalties were 10, 100 and 500 on the sum loss, and separate models used 100. Intercepts are unpenalized. Predictor scaling is refitted exclusively on eligible matured examples at each fit.",
             "",
             "The documented real 2004–2009 ETF archive supplies predictor warm-up. Selection uses expanding monthly fits and three purged annual validation windows in 2007–2009. Targets must mature strictly before the fit date. The final h feature dates of each annual validation window are removed so validation labels stay inside that window. "
             "Qualification requires positive pooled loss gain, gains in at least two windows, and positive ranking for relative returns. The strongest simple comparator in each window sets the hurdle. The monthly out-of-sample fits continue into each RL training fold. "
             "Predictors freeze at the last training close, which is the decision timestamp for the first development trade. Cached prediction dates include each decision close, with fit ranges, maturity dates, source, training-data and coefficients hashes in the manifest.",
             "",
             "All RL training dates, features in the original 50 positions, evaluation calendars and accounting remain the original V1 protocol. Additional inputs are fixed-scale transforms of cached predictions at the same close. There is no extra observation normalization fitted on future RL dates. "
             "The 2019–2021 fold was excluded from V9 nomination and checkpoint choice. The three development folds were extensively reused, 2004–2009 already supplied V7 training, and the 2022–2025 test was previously consumed. The study has no independent untouched confirmation period.",
             "", "## Predictor validation","",
             "| Target | Best model by mean loss gain | Eligible | Gain over strongest baseline | Positive blocks | Rank IC | 90% block interval |",
             "| --- | --- | --- | ---: | ---: | ---: | --- |"]
    for name,results in validation["results"].items():
        winner = validation["selection"].get(name,max(results,key=lambda k:results[k]["mean_loss_gain"]))
        stat = results[winner]
        interval = stat["pooled_gain_interval_90"]
        lines.append(f"| {name} | {winner} | {'yes' if name in validation['selection'] else 'no'} | {stat['mean_loss_gain']:+.5f} | "
                     f"{stat['positive_blocks']} / 3 | {stat['mean_rank_ic']:.3f} | [{interval[0]:+.5f}, {interval[1]:+.5f}] |")
    lines += ["","Risk comparisons use variance QLIKE. Continuous returns use MSE for selection and report MAE, RMSE, OOS R², correlation, rank IC and directional accuracy. Probability models use Brier loss, with log loss, ROC-AUC, class prevalence and calibration bins in the validation export. "
              "Uncertainty intervals resample blocks at least as long as the forecast horizon. They are descriptive and do not correct for checking multiple targets or choosing a model.",
              "", "| Loss-probability period | Brier | Baseline Brier | Log loss | AUC | Mean prediction | Event frequency |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if "loss20" in validation["selection"]:
        model = validation["selection"]["loss20"]
        periods = [(r["period"],r["prediction"],r["baselines"]["historical_mean"])
                   for r in validation["results"]["loss20"][model]["blocks"]]
        periods.extend((f"Outer {fold}",r["loss20"]["predictor"],r["loss20"]["baseline"])
                       for fold,r in outer.items() if "loss20" in r)
        for name,pred,baseline in periods:
            auc = f"{pred['roc_auc']:.3f}" if pred["roc_auc"] is not None else "—"
            lines.append(f"| {name} | {pred['brier']:.5f} | {baseline['brier']:.5f} | {pred['log_loss']:.4f} | {auc} | "
                         f"{pct(pred['mean_prediction'])} | {pct(pred['mean_actual'])} |")
    lines += ["","Outer predictor scores were computed after the RL design was locked, using only targets maturing inside the observed development fold. The outer predictor audit did not drive model or feature selection.",
              "",
              "## Hybrid configurations and feasibility","",
              "| Arm | Family | Forecast components | Observations | Trainable parameters | First-fold pilot wall sec |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for name,spec in decision["options"].items():
        row = next((r for r in rows if r["name"]==name),None)
        pilot = next((r for r in state["runtime"] if r["stage"]=="A feasibility" and r["name"]==name),None)
        if row:
            lines.append(f"| {name} | {spec['family']} | {spec['components']} | {row['observations']} | "
                         f"{row['parameters']['total']:,} | {format(pilot['wall_seconds'],'.2f') if pilot else '—'} |")
    lines += ["","Zero-input controls retrain policies with the indicated extra dimensions held at zero. The return, relative-strength and realized-volatility branches required qualified predictors. The downside profile combines representations of a single qualified target. Forecast dispersion and calibration were audited separately. With only one qualifying signal and a block interval spanning zero, the screen used no extra uncertainty feature.",
              "", "## Seed-42 screening and PPO transfer",""]
    names = ("Control","TQC-Control",*decision["options"])
    table(lines,[(name,b,g) for name in names for b in BUDGETS if (g:=group(name,b,(42,)))])
    lines += ["","## Multi-seed confirmation and preferred-budget references",""]
    table(lines,[(name,b,g) for name in ("Control","TQC-Control",*decision["confirmed"],*decision["neutral_retrains"])
                 for b in (*BUDGETS,LONG) if len(g:=group(name,b))==9])
    lines += ["",f"TQC confirmation order: {', '.join(decision['ranked_tqc']) or 'none'}.",
              f"PPO transfer: {decision['transfer'] or 'the registered trigger was not met'}.",
              f"Extended runs: {', '.join(decision['long']) or 'none'}.",
              "", "| Hybrid | Budget | Gate results | Fold Sharpe Δ vs matched algorithm | Seed SD | Fold SD |",
              "| --- | ---: | --- | --- | ---: | ---: |"]
    for name,checks in decision["checks"].items():
        peer = "Control" if name.startswith("PPO-") else "TQC-Control"
        for key,tests in checks.items():
            b = int(key)
            a = [agg(group(name,b,periods=(f,))) for f in folds]
            z = [agg(group(peer,b,periods=(f,))) for f in folds]
            s = [agg(group(name,b,(seed,))) for seed in SEEDS]
            lines.append(f"| {name} | {b:,} | "+", ".join(f"{k} {'pass' if v else 'fail'}" for k,v in tests.items())+
                         " | "+" / ".join(f"{x-y:+.3f}" for x,y in zip(a,z))+f" | {stdev(s):.3f} | {stdev(a):.3f} |")
        b = decision["chosen"][name]
        extra,control = group(name,b,EXTRA_SEEDS),group(peer,b,EXTRA_SEEDS)
        if len(extra)==len(control)==6:
            lines += [f"| {name} additional seeds | {b:,} | Exploratory paired Sharpe Δ {agg(extra)-agg(control):+.3f} | — | — | — |"]
    lines += ["","### Predictive-only and registered causal portfolios",""]
    for book in (predictive,benchmark):
        names_now = list(book.values())[0] if book else {}
        entries = [(name,"—",[{"fold":fold,"scores":policies[name]} for fold,policies in book.items()]) for name in names_now]
        if entries:
            table(lines,entries)
            lines.append("")
    by = defaultdict(list)
    for row in diagnostics:
        by[row["name"],row["budget"]].append(row)
    lines += ["","## Generalization and learned patience","",
              "| Model | Budget | Cells | In-sample Sharpe | Dev Sharpe | Sharpe gap | Exact Hold | Actual no-fill | Longest Hold | Consecutive fills |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (name,b),g in by.items():
        t,d = ([r[key] for r in g] for key in ("in_sample","original"))
        a = mean(r["sharpe"] or 0. for r in t)
        z = mean(r["sharpe"] or 0. for r in d)
        average = lambda key:mean(r[key] for r in d)
        lines.append(f"| {name} | {b:,} | {len(g)} | {a:.3f} | {z:.3f} | {a-z:+.3f} | "
                     f"{pct(average('zero_intensity_fraction'))} | {pct(average('actual_no_fill_fraction'))} | "
                     f"{average('longest_hold'):.1f} | {pct(average('consecutive_fill_fraction'))} |")
    lines += ["","## Retrospective timing and forecast interventions","",
              "Exposure and risk matching use realized development exposures and risk. Forecast shuffles, forecast delays, historical-frequency substitutions, and inference neutralization can shift a trained policy outside its original observation distribution. They are separate from neutral-input retraining. Forecast-use diagnostics compare realized eligible 20-session outcomes conditional on executed fills versus no fills. Differences do not establish causality.",
              "", "| Policy | Decisions | Cells | Replay | Sharpe | Net return | Costs USD | Turnover | Cash |",
              "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for (name,b),grouped in by.items():
        for bundle in ("timing","forecast_ablations"):
            eligible = [r for r in grouped if bundle in r]
            if not eligible:
                continue
            for label in ("model",*eligible[0][bundle]):
                if label=="model" and bundle=="forecast_ablations" and "timing" in eligible[0]:
                    continue
                metrics = [r["original"] if label=="model" else r[bundle][label]["metrics"] for r in eligible]
                av = lambda key:mean(r[key] or 0. for r in metrics)
                lines.append(f"| {name} | {b:,} | {len(eligible)} | {label} | {av('sharpe'):.3f} | {pct(av('net_return'))} | "
                             f"{av('costs'):.2f} | {av('turnover'):.2f}× | {pct(mean(r['allocation']['USD'] for r in metrics))} |")
    runtime = state["runtime"]
    top = {}
    for row in sorted(rows,key=lambda r:r["budget"]):
        if not row.get("source"):
            top[row["name"],row["fold"],row["seed"]] = row
    tested = read(output/"tests.json")["summary"] if (output/"tests.json").exists() else "see suite output"
    diag = read(output/"diagnostic-runtime.json")
    lines += ["","## Runtime and verification","",
              f"Predictive fitting and validation took {provenance['wall_seconds']:.2f} wall and {provenance['cpu_seconds']:.2f} CPU seconds. "
              f"New RL training covered {len(top)} trajectories, {sum(r['budget'] for r in top.values()):,} decisions, "
              f"and {sum(r['training']['gradient_updates'] for r in top.values()):,} optimizer steps. "
              f"RL workers used {sum(r['cpu_seconds'] for r in runtime)/60:.2f} CPU minutes and the registered study took "
              f"{decision['wall_seconds']/60:.2f} minutes wall time. Diagnostics took {diag['wall_seconds']/60:.2f} wall minutes.",
              "",
              f"Verified {n:,} financial and benchmark records and {p:,} paired matched-budget comparisons. "
              f"Runner rejected {len(state['failures'])} cells. Automated verification: {tested}. "
              "V1–V8 checkpoints and prior research artifact hashes, all three official paper ledgers, and both sealed reserve digests match.",
              "",
              "[Predictor validation](predictor-validation.json) · [Prediction manifest](prediction-manifest.json) · "
              "[Locked outer forecast assessment](outer-predictor-skill.json) · [Financial export](per-fold-seed-cost.csv) · "
              "[Matched gaps](paired-algorithm-deltas.csv) · [Preferred-budget comparisons](preferred-budget-deltas.csv) · "
              "[Diagnostics](diagnostic-comparisons.csv) · [Promotion checks](selection.json)",
              ""]
    (output/"research-results.md").write_text("\n".join(lines))
    print("Verified",n,"financial rows and",p,"paired differences",flush=True)


if __name__=="__main__":
    report()

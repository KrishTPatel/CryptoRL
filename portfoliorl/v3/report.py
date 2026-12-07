"""Verify and report V3 reward learning, financial outcomes, and regimes."""

import csv
import gzip
import json
from collections import defaultdict
from statistics import mean

import numpy as np
import pandas as pd

from portfoliorl.v2.protocol import folds
from portfoliorl.v2.report import flatten
from portfoliorl.v2.run import average, find
from portfoliorl.v3.run import CONFIRM, EXTEND, OUTPUT, SCREEN, V2, read


def pct(value):
    return f"{value:.2%}"


def replay(directory, label, cost):
    with gzip.open(directory/f"{label}-cost{cost}.json.gz","rt") as stream:
        return json.load(stream)


def verify_and_export(output, results):
    histories = {fold.name:fold for fold in folds()}
    common = {name:[str(date.date()) for date in fold.evaluation] for name,fold in histories.items()}
    rows = []
    audits = {}
    count = 0

    def check(directory,label,fold,cost,specification):
        value = replay(directory,label,cost)
        assert value["metrics"]==specification
        assert [row["date"] for row in value["replay"]]==common[fold]
        assert value["replay"][-1]["equity"]==specification["ending_equity"]
        assert all(step["cash"]>=0 and min(step["shares"])>=0 for step in value["replay"])
        return value["replay"]

    def export(label,fold,scenarios,directory,fields):
        nonlocal count
        standard = None
        for cost,metrics in scenarios.items():
            steps = check(directory,label,fold,cost,metrics)
            count += 1
            if cost=="1":
                standard=steps
        rows.extend(flatten(fields,scenarios,("SPY","QQQ","TLT","GLD","USD")))
        return standard

    selected = read(output/"confirmation-plan.json")
    extended = read(output/"extension-plan.json")
    for row in results["runs"]:
        path = V2 if "source" in row else output
        label = row["label"]
        assert row["observation"]==50
        assert (path/f"{label}.zip").is_file()
        assert row["decisions"]=={SCREEN:25088,CONFIRM:50176,EXTEND:100352}[row["budget"]]
        spec = {key:value for key,value in row.items() if key not in ("scores","reward")}
        spec.update(row.get("reward",{}))
        standard = export(label,row["fold"],row["scores"],path,spec)
        if row["budget"]==CONFIRM and row["config"] in ["Control",*selected] or (
            row["budget"]==EXTEND and row["config"] in ["Control",*extended]
        ):
            audits[label]=regime_table(histories[row["fold"]],standard)
        if path==output:
            assert (path/f"{label}-learning.json").is_file()
    for fold, labels in results["benchmarks"].items():
        for name,scenarios in labels.items():
            label = f"{fold}-benchmark-{name}"
            standard = export(label,fold,scenarios,V2,{"label":label,"fold":fold,"config":name})
            if name=="Monthly momentum":
                audits[label]=regime_table(histories[fold],standard)
    csv_write(output/"per-fold-seed-cost.csv",rows)
    write_regimes(output,audits)
    return count,audits


def csv_write(path, rows):
    headers = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,headers)
        writer.writeheader()
        writer.writerows(rows)


def regime_table(fold, rows):
    history = fold.history.xs("close",axis=1,level=1)
    market = history[["SPY","QQQ"]].pct_change().mean(axis=1)
    trend = (1+market).rolling(20).apply(np.prod,raw=True)-1
    volatility = market.rolling(20).std()*np.sqrt(252)
    dates = pd.DatetimeIndex([row["decision"] for row in rows])
    trend = trend.reindex(dates)
    volatility = volatility.reindex(dates)
    returns = np.diff(np.log([10000.,*(row["equity"] for row in rows)]))
    weights = np.asarray([row["weights"] for row in rows])
    filled = np.asarray([bool(row["trades"]) for row in rows])
    costs = np.asarray([row["costs"] for row in rows])
    traded = np.asarray([row["turnover"] for row in rows])
    masks = {"rising":trend.gt(.02),"falling":trend.lt(-.02),
             "high_volatility":volatility.ge(.20),"low_volatility":volatility.lt(.12)}
    return [{"regime":name,"sessions":int(mask.sum()),"mean_daily_log_net":float(returns[mask].mean()),
             "cash":float(weights[mask,-1].mean()),"defensive":float(weights[mask,2:].sum(axis=1).mean()),
             "rebalance_rate":float(filled[mask].mean()),"avg_cost_usd":float(costs[mask].mean()),
             "avg_turnover":float(traded[mask].mean())} for name,mask in masks.items() if mask.any()]


def write_regimes(output,audits):
    csv_write(output/"regimes.csv",[{"label":label,**row} for label,rows in audits.items() for row in rows])


def table(lines, group):
    lines.extend(["| Policy | Runs | 0× net | 1× net | 2× net | CAGR | Sharpe | Sortino | Max DD | Volatility | Calmar | Costs USD | Turnover | Rebalances | No trade | Cash | HHI |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for name,rows in group.items():
        costs=[average(rows,str(cost)) for cost in range(3)]
        one = [row["scores"]["1"] for row in rows]
        mean_of=lambda key:mean(value[key] or 0. for value in one)
        line=[name,str(len(rows)),*[pct(stats["net_return"]) for stats in costs],
              pct(costs[1]["cagr"]),f"{costs[1]['sharpe']:.3f}",f"{mean_of('sortino'):.3f}",
              pct(costs[1]["max_drawdown"]),pct(mean_of("volatility")),f"{mean_of('calmar'):.3f}",
              f"{mean_of('costs'):.2f}",f"{mean_of('turnover'):.2f}×",f"{mean_of('rebalances'):.1f}",
              pct(costs[1]["zero_intensity_fraction"]),pct(mean(value["allocation"]["USD"] for value in one)),
              f"{mean_of('concentration'):.3f}"]
        lines.append("| "+" | ".join(line)+" |")


def main(output=OUTPUT):
    results = read(output/"results.json")
    design = read(output/"design.json")
    selection = read(output/"selection.json")
    pairs = read(output/"pairs.json")
    before,after = (read(output/f"{stage}.json") for stage in ("before","after"))
    assert before["v1"]["research"]==after["v1"]["research"]
    assert before["v2"]==after["v2"] and before["reserve"]==after["reserve"]
    n,regimes = verify_and_export(output,results)
    screened = design["screen"]|pairs["configs"]
    second = read(output/"seed42-50k-plan.json")
    candidates = read(output/"confirmation-plan.json")
    cohort = ["Control",*candidates]
    initial = {"Control":find(results,"Control",42,SCREEN),
               **{name:find(results,name,42,SCREEN) for name in screened}}
    assert all(len(rows)==3 for rows in initial.values())
    confirmed = {name:find(results,name,budget=CONFIRM) for name in cohort}
    assert all(len(rows)==9 for rows in confirmed.values())
    benchmarks = {name:[{"scores":group[name]} for group in results["benchmarks"].values()]
                  for name in next(iter(results["benchmarks"].values()))}
    lines = ["# PortfolioRL V3 reward optimization","",
             "The same 50-input observations, train-only fold normalizers, 64×64 actor and critic, next-open execution, action mapping, PPO settings, and matched date ranges were used throughout. The V2 25k Control is reused. Candidates and Control use the same checkpoint reload procedure at 50k. A pre-screen continuation amendment changed that procedure and preserved the original draft. The promotion thresholds are identical to V2.",
             "",
             "Let b = 100 × ln(Vnext / Vprevious) after fees and slippage. The learning reward is b − λT × gross turnover − λD × positive drawdown increment − λL × max(−b, 0) − λV × b². Drawdown uses cumulative portfolio equity, downside uses session losses, and the quadratic term implements a mean–second-moment growth objective rather than realized Sharpe. Penalties change learning alone. Zero-intensity action handling and simulated equity use the original engine.",
             "",
             "Nonzero penalty centers target 15% of a typical absolute net-log reward per nonzero penalty event, from 756 randomized decisions in the earliest training fold. The existing turnover coefficient defines its own center. Ranks use equal-fold Sharpe first and CAGR second, with cost scenarios replayed separately. Return and risk table cells average fold/seed results. Undefined ratios are mapped to zero for the aggregates, consistent with the inherited policy ranking convention.",
             "", "| Fold | Training (inclusive) | Development (inclusive) | Sessions scored |","| --- | --- | --- | ---: |"]
    for fold in design["folds"]:
        lines.append(f"| {fold['id']} | {fold['train_first']}–{fold['train_last']} | {fold['eval_first']}–{fold['eval_last']} | {fold['eval_sessions']} |")
    lines+=["","## Exact coefficients","",
             "| Reward configuration | Turnover | Drawdown | Downside | Growth second moment |","| --- | ---: | ---: | ---: | ---: |"]
    for name,terms in {"Control":design["control"],**screened}.items():
        lines.append("| "+" | ".join([name,*[f"{terms[key]:.9g}" for key in ("turnover","drawdown","downside","second_moment")]])+" |")
    lines += ["","## 25,088 decisions, seed 42",""]
    table(lines,initial|benchmarks)
    lines += ["","## 50,176 decisions, seed 42 shortlist",""]
    table(lines,{name:find(results,name,42,CONFIRM) for name in ["Control",*second]})
    lines += ["","## Matched three-seed confirmation",""]
    table(lines,confirmed)
    lines+=["","| Policy | SPY | QQQ | TLT | GLD | Cash |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name,rows in confirmed.items():
        lines.append("| "+" | ".join([name,*[pct(mean(row["scores"]["1"]["allocation"][key] for row in rows))
                                        for key in ("SPY","QQQ","TLT","GLD","USD")]])+" |")
    lines += ["","| Candidate | Sharpe +0.10 | CAGR | Fold consistency | Seed consistency | Momentum Sharpe | Momentum CAGR | Drawdown | Double-cost Sharpe +0.05 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name,checks in selection["checks"].items():
        lines.append("| "+" | ".join([name,*["Pass" if value else "Fail" for value in checks.values()]])+" |")
    if selection["extended"]:
        lines += ["","### 100,352-decision extension",""]
        table(lines,{name:find(results,name,budget=EXTEND) for name in ["Control",*selection["extended"]]})
        for name,checks in selection["extension_checks"].items():
            lines += ["",f"**{name} extended gates** · " + ", ".join(f"{key} {'pass' if value else 'fail'}" for key,value in checks.items())]
    else:
        lines += ["","The 100k extension was not triggered by the preregistered gate."]
    if not selection["passed"]:
        leader = max(screened,key=lambda name:average(initial[name])["sharpe"])
        early = average(initial[leader])["sharpe"]
        later = average(find(results,leader,42,CONFIRM))["sharpe"]
        control = average(confirmed["Control"])
        low_drawdown = min(candidates,key=lambda name:average(confirmed[name])["max_drawdown"])
        conservative = average(confirmed[low_drawdown])
        cash = lambda name:mean(row["scores"]["1"]["allocation"]["USD"] for row in confirmed[name])
        all_cash = sum(row["scores"]["1"]["allocation"]["USD"]>=1-1e-10
                       for name in candidates for row in confirmed[name])
        variance = [read(output/f"{row['label']}-learning.json") for row in initial["V2"]]
        penalty_ratio = mean(row["reward"]["parts"]["second_moment"]["sum_over_abs_base"] for row in variance)
        explained = mean(row["final_optimizer"]["explained_variance"] for row in variance)
        lines += ["","## Findings","",
                  f"The highest 25k seed-42 Sharpe was {early:.3f} for {leader}. Its matched 50k Sharpe was {later:.3f}. "
                  "The progression table below records how rankings changed under longer training.",
                  "",
                  f"{low_drawdown} had the lowest drawdown among finalists ({pct(conservative['max_drawdown'])} versus "
                  f"{pct(control['max_drawdown'])} for Control). Its cash exposure was {pct(cash(low_drawdown))} versus "
                  f"{pct(cash('Control'))} for Control. Across finalists {all_cash} confirmation runs held cash throughout. "
                  "The pooled regime table below breaks out returns and trading behavior.",
                  "",
                  f"The strongest single-family second-moment coefficient consumed {pct(penalty_ratio)} of aggregate absolute base reward "
                  f"at 25k, with mean critic explained variance of {explained:.3f}. "
                  "The experiment does not identify the causal contribution of timing versus asset exposure.",
                  "",
                  "V1 remains the incumbent. Development markets are shared across the three optimizer seeds, and the reward shortlist was selected on these same folds. No reserved confirmation or architecture optimization was run."]
    lines += ["","## Prior-market regime behavior","",
              "Market regime uses the trailing 20-session equity mix return and realized volatility at the decision close. Rising and falling use ±2%. High volatility is at least 20% annualized and low is below 12%. Returns are mean daily log growth, in basis points, on marked outcomes. Counts pool the confirmed runs and do not represent independent market sessions.",
              "", "| Policy | Regime | Sessions | Daily net bp | Cash | TLT + GLD + cash | Rebalance rate |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    clustered = defaultdict(list)
    labels = {row["label"]:row["config"] for rows in confirmed.values() for row in rows}
    for label,entries in regimes.items():
        name = labels.get(label,"Monthly momentum" if label.endswith("-benchmark-Monthly momentum") else None)
        if name:
            for entry in entries:
                clustered[name,entry["regime"]].append(entry)
    for (name,regime),rows in clustered.items():
        count=sum(row["sessions"] for row in rows)
        agg=lambda key:sum(row["sessions"]*row[key] for row in rows)/count
        lines.append("| "+" | ".join([name,regime,str(count),f"{agg('mean_daily_log_net')*10000:.2f}",
                                     *[pct(agg(key)) for key in ("cash","defensive","rebalance_rate")]])+" |")
    lines += ["", "## Reward strength and convergence", "",
              "| Policy at 25k, seed 42 | Turnover / absolute base | Drawdown / absolute base | Downside / absolute base | Second moment / absolute base | Approx. KL | Explained variance |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in screened:
        rows = [read(output/f"{row['label']}-learning.json") for row in initial[name]]
        ratios = [pct(mean(row["reward"]["parts"][field]["sum_over_abs_base"] for row in rows))
                  for field in ("turnover","drawdown","downside","second_moment")]
        lines.append("| "+" | ".join([name,*ratios,*[f"{mean(row['final_optimizer'][key] for row in rows):.3f}"
                                                    for key in ("approx_kl","explained_variance")]])+" |")
    lines+=["","| Confirmed policy | 25k Sharpe | 50k Sharpe | 50k approx. KL | 50k critic explained variance |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for name,rows in confirmed.items():
        early = find(results,name,budget=SCREEN)
        final = [read(output/f"{row['label']}-learning.json")["final_optimizer"] for row in rows]
        lines.append("| "+" | ".join([name,f"{average(early)['sharpe']:.3f}",f"{average(rows)['sharpe']:.3f}",
                                      *[f"{mean(item[key] for item in final):.3f}"
                                        for key in ("approx_kl","explained_variance")]])+" |")
    trained = [row for row in results["runs"] if "source" not in row]
    lines+=["", "## Integrity and artifacts", "",
            f"Verified {n} replay archives across all configurations, checkpoints, folds, and cost conditions. "
            f"Saved {len(trained)} new trained checkpoints, plus reused V2 Control at 25k. "
            f"Recorded PPO learning time was {sum(item['seconds'] for item in trained)/60:.2f} CPU minutes "
            f"with high-water RSS {max(item['rss_high_water_MiB'] for item in trained):.0f} MiB.",
            "",
            f"Matched {len(after['v1']['research'])} protected V1 file hashes and {len(after['v2'])} V2 file hashes. "
            f"Official paper ledgers {'matched their starting hashes' if before['v1']['paper']==after['v1']['paper'] else 'advanced independently during the run'}. "
            "The 229-session 2026 reserve digest matched. The study used 2010–2021 market data exclusively.",
            "", "[Per-fold, per-seed, per-cost CSV](per-fold-seed-cost.csv) · [Regime CSV](regimes.csv) · [Design](design.json) · [All financial metrics](results.json) · [Promotion checks](selection.json)",
            "", "Reproduce with `python -m portfoliorl.v3.run` and `python -m portfoliorl.v3.report`.",
            ""]
    (output/"research-results.md").write_text("\n".join(lines))
    print("Verified",n,"replays;",len(trained),"new checkpoints")


if __name__=="__main__":
    main()

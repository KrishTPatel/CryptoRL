"""Summarize and verify the completed observation-only development experiment."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from cryptorl.etf.data import digest
from portfoliorl.v2.run import OUTPUT

COSTS = ("0","1","2")
PARAMETERS = ("sharpe","cagr","net_return","volatility","max_drawdown","sortino","calmar",
              "costs","turnover","rebalances","zero_intensity_fraction","concentration",
              "mean_sessions_between","lower_signal_clip_count","upper_signal_clip_count")


def read(path):
    return json.loads(path.read_text())


def pct(value):
    return f"{value:.2%}"


def n(value):
    return f"{value:.3f}" if value is not None else "—"


def verify(output, design, results):
    dates = {fold["id"]:(fold["eval_first"],fold["eval_last"],fold["eval_sessions"])
             for fold in design["folds"]}
    expected = {}
    for row in results["runs"]:
        expected[row["label"]] = (row["fold"],row["scores"])
        assert row["decisions"] == {25000:25088,50000:50176}[row["budget"]]
        assert (output/f"{row['label']}.zip").is_file()
    for fold, benchmarks in results["benchmarks"].items():
        for name,scores in benchmarks.items():
            expected[f"{fold}-benchmark-{name}"] = (fold,scores)
    count = 0
    common = {}
    for label,(fold,scores) in expected.items():
        for cost in COSTS:
            with gzip.open(output/f"{label}-cost{cost}.json.gz","rt") as stream:
                replay = json.load(stream)
            path = replay["replay"]
            first,last,length = dates[fold]
            calendar = [record["date"] for record in path]
            assert (calendar[0],calendar[-1],len(calendar)) == (first,last,length)
            assert calendar == common.setdefault(fold,calendar)
            assert replay["metrics"] == scores[cost]
            assert replay["metrics"]["ending_equity"] == path[-1]["equity"]
            assert all(row["cash"]>=0 and min(row["shares"])>=0 for row in path)
            count += 1
    reserved = output.parent/"reserved_2026"
    if (reserved/"manifest.json").exists():
        path = reserved/"manifest.json"
        assert digest(path)==(reserved/"manifest.sha256").read_text().strip()
        for filename,checksum in read(path)["files"].items():
            assert digest(reserved/filename)==checksum
    return count


def flatten(run, costs, instruments):
    for cost,metric in costs.items():
        alloc = metric["allocation"]
        yield {**run,"cost_multiplier":cost,**{key:metric[key] for key in metric if key!="allocation"
                                               and not isinstance(metric[key],(dict,list))},
               **{f"allocation_{symbol}":alloc[symbol] for symbol in instruments},
               "intensity_p10":metric["intensity_quantiles"][0],
               "intensity_p50":metric["intensity_quantiles"][1],
               "intensity_p90":metric["intensity_quantiles"][2],
               "regimes":json.dumps(metric["regimes"],separators=(",",":"))}


def csv_report(output, results):
    instruments = ["SPY","QQQ","TLT","GLD","USD"]
    rows=[]
    for row in results["runs"]:
        rows.extend(flatten({key:value for key,value in row.items() if key!="scores"},row["scores"],instruments))
    for fold, scores in results["benchmarks"].items():
        for label,costs in scores.items():
            rows.extend(flatten({"config":label,"fold":fold,"label":f"{fold}-{label}","seed":None,
                                 "budget":None},costs,instruments))
    headers=list(dict.fromkeys(key for row in rows for key in row))
    with (output/"per-fold-seed-cost.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,headers)
        writer.writeheader()
        writer.writerows(rows)


def stats(rows, cost):
    values = [row["scores"][cost] for row in rows]
    out = {key:mean(item[key] or 0. for item in values) for key in PARAMETERS}
    out["defined_sharpe"] = sum(value["sharpe"] is not None for value in values)
    for sym in values[0]["allocation"]:
        out[sym] = mean(value["allocation"][sym] for value in values)
    return out


def main(output=OUTPUT):
    design=read(output/"design.json")
    results=read(output/"results.json")
    selection=read(output/"selection.json")
    audit=read(output/"feature-audit.json")
    direct=read(output/"paired-action-sensitivity.json")
    counterfactual=read(output/"diagnostics.json")
    count=verify(output,design,results)
    csv_report(output,results)
    before=read(output/"v1-before.json")
    after=read(output/"v1-after.json")
    assert before["research"]==after["research"]
    groups=defaultdict(list)
    for row in results["runs"]:
        groups[row["config"],row["budget"]].append(row)
    benchmarking = {label:[{"scores":sources[label]} for sources in results["benchmarks"].values()]
                    for label in next(iter(results["benchmarks"].values()))}
    initial = {config:[row for row in rows if row["seed"]==42]
               for (config,budget),rows in groups.items() if budget==50000}
    confirmed = {name:groups[name,50000] for name in selection["confirmed"]}
    assert len(initial)==6 and all(len(rows)==3 for rows in initial.values())
    assert len(confirmed)==3 and all(len(rows)==9 for rows in confirmed.values())
    lines=["# PortfolioRL V2 observation ablation","",
           "Development research only. The 2022–2025 V1 result was not used as an independent V2 test or as a V2 training slice.",
           "", "## Observation design", "",
           "V1 has 40 market fields and ten portfolio fields. Each ETF supplies simple 1-, 5-, 20- and 60-session returns, close/SMA20 − 1, RSI14 from rolling gain and absolute movement, relative 12/26/9 MACD histogram with bounded five-span exponential windows, 20-session realized volatility (sample standard deviation), volume relative to its 20-session mean, and 20-session return minus the four-ETF mean. The portfolio fields are four ETF weights, cash weight, log equity growth, drawdown, exponentially smoothed turnover and costs (0.1 current weight), and sessions since a fill divided by 252 and capped at one.",
           "", "V1 z-scores market features using population mean and standard deviation on training data, with a small scale floor. It leaves portfolio fields in their natural units. Market observations have no z-score clip. RSI, weights, drawdown and rebalance age have natural or explicit bounds. MACD is the V1 bottleneck at 174 closes. Missing or invalid source candles are rejected by ingestion. The V2 processor rejects any nonfinite market feature after its common 252-session (253-close) warm-up.",
           "", "| Configuration | V2 additions | Fields | Trainable parameters |",
           "| --- | --- | ---: | ---: |"]
    descriptions={"Control":"Exact V1 feature order","M":"Per ETF 120/252-session simple returns, close/SMA200 − 1, and difference between consecutive 20-session log-return blocks",
                  "R":"Per ETF centered rank of 60-session returns and universe-centered return/60-day risk, plus 20-session cross-sectional return dispersion",
                  "G":"Per ETF volatility 10/60 ratio, 60-day rolling drawdown and 20-day downside share; mean 60-day pair correlation, SPY–TLT 20 minus 60-day correlation, and breadth above SMA50",
                  "P":"Cash-inclusive concentration, five-session portfolio log return, volatility from up to 20 spaced portfolio marks, four asset-level unrealized P/L fractions and weight above SMA200",
                  "All":"All four additions"}
    for cfg in design["groups"]:
        row=initial[cfg][0]
        lines.append(f"| {cfg} | {descriptions[cfg]} | {row['observation']} | {row['parameters']:,} |")
    lines+=["","Only inputs and the corresponding first-layer parameter counts changed. The reward, action projection, execution simulator, separate 64×64 tanh actor/critic, PPO optimizer, fixed hyperparameters, and 252-decision episode length are shared. The same cutoff applies to all architectures. V2 market normalization uses a separate training-only mean and population standard deviation per fold after the shared warm-up. P calibration uses 1,008 training-only simulated decisions and the same standardization method. The base fields are left intact for a controlled ablation. Existing 5/20/60-session momentum, SMA20 and vol20 are not appended again.",
            "", "### Training-only redundancy audit", "",
            "| Feature pair | Correlation on V1 training data |","| --- | ---: |"]
    for row in audit["v1_correlated_pairs"][:8]:
        lines.append(f"| {row['left']} / {row['right']} | {row['correlation']:.3f} |")
    lines+=["","The P inputs supply explicit scalar concentration and position P/L. Turnover and cost state are already present in V1; the original development replay has a median exponentially smoothed cost fraction of 0.00000181, small relative to common ETF weights. A total of 5.5% of its V1 observations were all cash, a meaningful state at the natural weight boundary.",
            "", "V1 can see short/medium trends and 20-session relative strength. It cannot directly see annual trends, opportunity ranks, cross-asset correlation changes, mark-to-market unrealized P/L by asset, or recent portfolio-return dynamics. Correlated SPY/QQQ indicators and overlaps between long-term trend representations limit the independent information added by larger observations.",
            "", "For TLT, 120-session momentum and distance above SMA200 correlate 0.947–0.954 in the three training folds. The V2-M comparison keeps both to preserve its registered design, with this overlap flagged for potential pruning. In 2019–2021, 3.34% of M values and 2.12% of G values were more than three training standard deviations from center.",
            "", "[Full raw feature distributions, cross-correlations, V1 reconstructed portfolio observations, and development drift](feature-audit.json)",
            "", "## Registered folds and budgets", "",
            "| Fold | Train (inclusive) | Validation (inclusive) | Train / evaluation sessions |",
            "| --- | --- | --- | ---: |"]
    for row in design["folds"]:
        lines.append(f"| {row['id']} | {row['train_first']} to {row['train_last']} | {row['eval_first']} to {row['eval_last']} | {row['train_sessions']:,} / {row['eval_sessions']:,} |")
    lines+=["", "Each independent run wrote checkpoints at 25,088 and 50,176 decisions, rounded to 512-step rollouts. Seed 42 trained all six configurations. Seeds 123 and 456 confirmed the top two challengers and Control. Epochs repeatedly revisit the registered training sessions. The benchmark and model rows score identical dates and start at $10,000. Every table weights fold/seed rows equally and uses zero as the selection convention for undefined cash Sharpe.",
            "", "### Seed 42, initial ablation at 50,176 decisions", ""]
    def comparison(data):
        columns="| Policy | 0× net | 1× net | 2× net | 1× CAGR | Sharpe | Sortino | Calmar | Volatility | Drawdown | Costs | Turnover | Rebalances | No trade | HHI |"
        lines.extend([columns,"| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name,rows in data.items():
            off,base,high=[stats(rows,cost) for cost in COSTS]
            values=[name,pct(off["net_return"]),pct(base["net_return"]),pct(high["net_return"]),
                    pct(base["cagr"]),n(base["sharpe"]),n(base["sortino"]),n(base["calmar"]),pct(base["volatility"]),
                    pct(base["max_drawdown"]),f'USD {base["costs"]:.2f}',f'{base["turnover"]:.2f}×',
                    f'{base["rebalances"]:.1f}',pct(base["zero_intensity_fraction"]),n(base["concentration"])]
            lines.append("| "+" | ".join(values)+" |")
    comparison({**initial,**benchmarking})
    lines+=["","### Three-seed confirmation at 50,176 decisions",""]
    comparison(confirmed)
    lines+=["","| Configuration | SPY | QQQ | TLT | GLD | USD cash |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name,rows in {**confirmed,"Monthly momentum":benchmarking["Monthly momentum"]}.items():
        values=stats(rows,"1")
        lines.append("| "+" | ".join([name,*[pct(values[t]) for t in ("SPY","QQQ","TLT","GLD","USD")]])+" |")
    lines+=["","| Candidate | Sharpe gain | CAGR | Fold consistency | Seed consistency | Momentum Sharpe | Momentum CAGR | Drawdown | Double costs |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for candidate,checks in selection["checks"].items():
        lines.append("| "+" | ".join([candidate,*["Pass" if passed else "Fail" for passed in checks.values()]])+" |")
    promoted = selection["promoted"]
    lines += ["", "## Research decision", "",
              ("Registered promotion gates passed: " + ", ".join(promoted) + ". The incumbent paper deployments were kept frozen."
               if promoted else "Neither challenger passed the registered gate. V1 remains the incumbent; no longer-budget experiment was justified by the promotion rule."),
              "", "The three evaluation slices are development data. The expanding training folds share market history and each timestamp covers the same four ETFs. Repeated decisions and the three optimizer seeds do not add independent market history. Larger feature groups may increase estimation variance. A retrained Control is the appropriate comparator here; the original V1 2022–2025 test is a different period.",
             ]
    if not promoted:
        control = stats(confirmed["Control"],"1")
        momentum = stats(confirmed["M"],"1")
        combined = stats(confirmed["All"],"1")
        lines += ["",
                  f"M gained {momentum['sharpe']-control['sharpe']:+.3f} Sharpe against the required +0.10. "
                  f"Its CAGR moved from {pct(control['cagr'])} to {pct(momentum['cagr'])}, while average episode "
                  f"turnover rose from {control['turnover']:.2f}× to {momentum['turnover']:.2f}×. "
                  f"All earned a higher CAGR of {pct(combined['cagr'])}, with Sharpe {combined['sharpe']:.3f} and larger drawdown. "
                  "It ranked much higher on the 2019–2021 fold than on the two earlier folds. "
                  "At seed 42, R and P deteriorated from 25k to 50k, so more updates did not consistently improve development performance.",
                  "", "If the next phase stays observation-only, M is the strongest challenger to revisit. Its overlapping long-horizon features make a smaller momentum subset the cleanest follow-up against Control, with fresh preregistered comparisons. No smaller-subset policy was trained in this phase."
                 ]
    lines+=["","[Per-fold, per-seed and per-cost CSV](per-fold-seed-cost.csv) · [Full JSON scores and benchmarks](results.json) · [Registered design and thresholds](design.json)",
            "", "### Training progression", "",
            "| Configuration | Matched runs | 25k → 50k mean dev Sharpe | Approx. PPO KL at 50k | Critic explained variance at 50k |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for name, rows in initial.items():
        final=confirmed.get(name,rows)
        labels={(row["fold"],row["seed"]) for row in final}
        early=[row for row in groups[name,25000] if (row["fold"],row["seed"]) in labels]
        metrics=[read(output/f'{row["label"]}-learning.json')["final_optimizer"] for row in final]
        lines.append(f"| {name} | {len(final)} | {n(stats(early,'1')['sharpe'])} → {n(stats(final,'1')['sharpe'])} | "
                     f"{n(mean(item['approx_kl'] for item in metrics))} | {n(mean(item['explained_variance'] for item in metrics))} |")
    lines+=["","### Feature sensitivity",
            "", "All paired interventions keep the actual portfolio state fixed, substitute zero in the standardized inputs of one added group, and compare the deterministic targets and intensities. The second set of interventions recomputes the entire net portfolio path. M-long isolates 120/252 returns and SMA200 distance; G-volatility isolates the volatility ratio and downside share. Effects describe sensitivity to interventions on correlated inputs and provide no causal attribution of profitability.",
            "", "| Initial configuration · group | Mean target-weight L1 change | Mean executed-intent L1 change | Mean absolute intensity change | Zero-gate flips across three folds |",
            "| --- | ---: | ---: | ---: | ---: |"]
    by=defaultdict(list)
    for row in direct:
        by[row["config"],row["group"]].append(row["all"])
    for (config,group),rows in by.items():
        lines.append(f"| {config} · {group} | {pct(mean(x['target_l1_mean'] for x in rows))} | "
                     f"{pct(mean(x['effective_weight_l1_mean'] for x in rows))} | "
                     f"{pct(mean(x['intensity_absolute_mean'] for x in rows))} | {sum(x['intensity_gate_flips'] for x in rows)} |")
    lines+=["","| Confirmed challenger · group | Original Sharpe | Neutralized Sharpe | Original turnover | Neutralized turnover |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for key in dict.fromkeys((row["config"],row["group"]) for row in counterfactual):
        rows=[item for item in counterfactual if (item["config"],item["group"])==key]
        lines.append("| "+" | ".join([f"{key[0]} · {key[1]}",*[n(mean(x[when][metric] or 0 for x in rows))
                      for metric in ("sharpe","turnover") for when in ("original","neutral")]])+" |")
    lines+=["", "[Market-conditioned paired effects](paired-action-sensitivity.json) · [Closed-loop neutralization](diagnostics.json)",
            "", "### Decisions by prior market regime", "",
            "Regimes are defined at the actual decision close using the trailing equal-equity SPY/QQQ 20-day compounded return (up >2%, falling <−2%) or volatility (high ≥20% annualized, low <12%). Portfolio weights are marked after the corresponding execution. The summary pools session counts within each confirmed cohort.",
            "", "| Policy | Regime | Sessions | TLT + GLD + cash | Cash | Rebalance rate |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    by_regime = defaultdict(list)
    for row in read(output/"decision-regimes.json"):
        by_regime[row["config"],row["regime"]].append(row)
    for (name,regime), rows in by_regime.items():
        sessions = sum(row["sessions"] for row in rows)
        values = [pct(sum(row[key]*row["sessions"] for row in rows)/sessions)
                  for key in ("defensive_weight","cash","rebalance_rate")]
        lines.append("| "+" | ".join([name,regime,f"{sessions:,}",*values])+" |")
    lines+=["", "[Individual fold and seed regime diagnostics](decision-regimes.json)",
            "", "### Integrity and runtime", "",
            f"Completed {len(results['runs'])} saved checkpoints across {len(results['runs'])//2} training runs. "
            f"PPO learning took {sum(row['seconds'] for row in results['runs'])/60:.2f} minutes on CPU, excluding replay and diagnostics. "
            f"Elapsed after saving the registered design was {(output/'v1-after.json').stat().st_mtime/60-(output/'design.json').stat().st_mtime/60:.2f} minutes on this run. "
            f"Peak process high-water RSS was {max(row['rss_high_water_MiB'] for row in results['runs']):.0f} MiB. "
            f"Verified {count} benchmark and candidate replay archives against the exact corresponding evaluation calendar.",
            "", f"The {len(after['research'])} protected V1 checksums match their pre-run values. "
            f"Paper ledger hashes {'match before and after the research run' if before['paper']==after['paper'] else 'changed during the separate running paper service; V2 never writes there'}.",
            "", "The 2026 data package contains 229 common sessions through November 30, separately hash-sealed and unused by V2. Past V1 operational warm-up may overlap parts of it. It is a strategy-unscored candidate confirmation slice with this qualification. Future prospective data remain the strongest independent check. [Yahoo Finance adjustment methodology](https://help.yahoo.com/kb/SLN28256.html)",
            "", "Reproduce the development phase with `python -m portfoliorl.v2.run`, then `python -m portfoliorl.v2.diagnose` and `python -m portfoliorl.v2.report`.",
            ""]
    (output/"research-results.md").write_text("\n".join(lines))
    print("Verified",count,"replay archives;",len(results["runs"]),"checkpoints")


if __name__=="__main__":
    main()

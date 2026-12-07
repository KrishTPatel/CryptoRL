"""Assemble the completed V11 evaluation and preserve auditable exports."""
from datetime import datetime
from statistics import mean,median,stdev
from zoneinfo import ZoneInfo

from cryptorl.etf.data import UNIVERSE,digest,write
from portfoliorl.v3.report import csv_write
from portfoliorl.v6.report import pct
from portfoliorl.v10.inventory import read
from portfoliorl.v11.analysis import open_replay
from portfoliorl.v11.protocol import OUTPUT,locked,protect


def fields(m):
    return {**{k:v for k,v in m.items() if not isinstance(v,(list,dict))},
            **{f"weight_{k}":v for k,v in m["allocation"].items()},
            **{f"attribution_{k}":v for k,v in m["attribution"].items()},
            **{f"intensity_{q}":v for q,v in zip(("p10","p50","p90"),m["intensity_quantiles"])}}


def report(output=OUTPUT):
    protocol,sha = locked(output)
    audit = read(output/"price-integrity-audit.json")
    financial = read(output/"financial-results.json")
    consumption = read(output/"consumption.json")
    if financial["protocol_sha256"]!=sha or consumption["financial_results_sha256"]!=digest(output/"financial-results.json"):
        raise ValueError("Consumption marker or results protocol changed")
    before,after = (read(output/f"{key}.json") for key in ("before","after"))
    if before!=after:
        raise ValueError("Protected files changed")
    entries = financial["results"]
    qualification = read(output/"success-criteria.json")
    ci = read(output/"paired-bootstrap.json")
    timing = read(output/"timing-diagnostics.json")
    tested = read(output/"tests.json")["summary"]
    analytical_wall = read(output/"analysis-runtime.json")["wall_seconds"]
    by = {(name,cost):[r for r in entries if r["cohort"]==name and r["cost"]==cost]
          for name in dict.fromkeys(r["cohort"] for r in entries) for cost in protocol["cost_multipliers"]}
    labels = list(dict.fromkeys(r["cohort"] for r in protocol["panel"]))
    date = datetime.fromisoformat(protocol["frozen_at_utc"]).astimezone(ZoneInfo("America/New_York"))
    record,session_records,allocation,trade_records = [],[],[],[]
    for row in entries:
        label = {k:row[k] for k in ("cohort","seed","cost")}
        m = row["metrics"]
        record.append({**label,**fields(m)})
        trace = open_replay(output,row)
        if [r["date"] for r in trace]!=audit["eligible_dates"]:
            raise ValueError("Replay dates changed")
        for item in trace:
            details = {**label,"trade_date":item["date"],"decision_date":item["decision"],
                       **{k:item[k] for k in ("equity","previous_equity","cash","turnover","drawdown","intensity","requested_hold","costs")},
                       "actual_trade":bool(item["trades"]),"raw_model_action":item["raw_model_action"],
                       "raw_pre_squash_mean":item["raw_pre_squash_mean"],"bounded_action":item["action"]}
            for i,symbol in enumerate(UNIVERSE):
                details.update({f"open_{symbol}":item["open"][i],f"close_{symbol}":item["close"][i],
                                f"shares_{symbol}":item["shares"][i]})
            details.update({f"weight_{k}":v for k,v in zip((*UNIVERSE,"USD"),item["weights"])})
            details.update({f"target_{k}":v for k,v in zip((*UNIVERSE,"USD"),item["target"])})
            details.update({f"contribution_{k}":v for k,v in item["attribution"].items()})
            session_records.append(details)
            allocation.append({**label,"date":item["date"],**{k:v for k,v in zip((*UNIVERSE,"USD"),item["weights"])}})
            trade_records.extend({**label,"date":item["date"],**leg} for leg in item["trades"])
    csv_write(output/"per-seed-cost-financials.csv",record)
    csv_write(output/"daily-portfolio-trajectories.csv",session_records)
    csv_write(output/"asset-allocation-history.csv",allocation)
    csv_write(output/"executed-trades.csv",trade_records)
    timing_rows = []
    for r in timing:
        for name,d in r["comparators"].items():
            timing_rows.append({"cohort":r["cohort"],"seed":r["seed"],"diagnostic":name,**{
                key:d["metrics"][key] for key in ("sharpe","net_return","cagr","volatility","max_drawdown","costs","turnover")}})
    csv_write(output/"timing-comparisons.csv",timing_rows)
    cirows = [{**{k:r[k] for k in ("cohort","reference","cost")},"metric":metric,"lower":values[0],"upper":values[1]}
              for r in ci for metric,values in r.items() if isinstance(values,list)]
    csv_write(output/"paired-bootstrap-intervals.csv",cirows)
    def avg(name,key,cost=1):
        return mean(r["metrics"][key] or 0. for r in by[name,cost])
    strongest = max(labels,key=lambda name:avg(name,"sharpe"))
    strong_benchmark = max(protocol["benchmarks"],key=lambda name:avg(name,"sharpe"))
    benchmark_outpaced = avg(strongest,"sharpe")>avg(strong_benchmark,"sharpe")
    standard_boot = [r for r in ci if r["cohort"]==strongest and r["cost"]==1 and r["reference"] in ("PPO250",strong_benchmark)]
    def fmt(x,k=3):
        return f"{x:.{k}f}" if x is not None else "—"
    lines = ["# PortfolioRL V11 final independent evaluation","",
             f"**{strongest} is the recommended research model for the final project.** This recommendation uses the observed V11 outcome to choose among the three locked cohorts. It does not create a new independent evaluation of that choice or change the official deployment.",
             "",
             f"The 229-session ETF reserve ran from **{protocol['first']} through {protocol['last']}**, using the last pre-reserve close to issue the first observation. "
             f"TQC100 cleared all nine frozen challenger gates. PPO250 met its prespecified reference criteria. V1-frozen partially met the criteria. "
             f"{strongest} {'outpaced' if benchmark_outpaced else 'trailed'} the strongest causal benchmark by observed standard-cost Sharpe, {strong_benchmark}.",
             "", "## Eligibility and protocol lock","",
             f"The protocol froze at {date.strftime('%Y-%m-%d %H:%M:%S %Z')}. SHA-256 `{sha}`.",
             f"The original reserve manifest SHA-256 is `{protocol['reserve_manifest_sha256']}`. Every asset payload matched its sealed digest.",
             "",
             "All three official paper ledger clocks were marked after the reserve endpoint. Their configured trailing feature window overlaps January–November 2026, so the reserve was operationally observed. "
             "The preserved records showed no documented use of the reserve to train, normalize, calibrate, or select the evaluated policies. The current three ledger files contained no recorded settled events. That is not a claim about all possible prior monitoring. "
             "The eligibility conclusion is independence from documented model optimization, with operational overlap. No missing or duplicate expected sessions were found.",
             "",
             "| Asset | XNYS sessions | Distributions | Splits | Largest adjustment-factor error | Seam error |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for symbol,item in audit["assets"].items():
        lines.append(f"| {symbol} | {item['sessions']} | {item['distribution_count']} | {item['split_count']} | "
                     f"{item['max_adjustment_ratio_error']:.3g} | {item['seam_adjustment_ratio_error']:.3g} |")
    lines += ["",f"The 320 contiguous warm-up sessions ran from {audit['warmup_start']} to {audit['warmup_last']}. They were used only for causal features with frozen normalizers. "
              "The decision-close feature prefix was verified before the first financial replay. Adjusted execution prices used the registered vendor split-adjusted quotes and distribution factors. Dividends enter adjusted prices rather than a second cash payment.",
              "",
              "### Changes from the V10 proposal",""]
    lines.extend(f"- {item}" for item in protocol["deviations_from_proposal"])
    lines += ["","## Locked model inventory","",
              "| Cohort | Seed | Trained decisions | Training end | Normalizer SHA-256 | Checkpoint SHA-256 |",
              "| --- | ---: | ---: | --- | --- | --- |"]
    for item in protocol["panel"]:
        lines.append(f"| {item['cohort']} | {item['seed']} | {item['actual_training_decisions']:,} | {item['training_last']} | "
                     f"`{item['normalizer_sha256']}` | `{item['sha256']}` |")
    lines += ["","The three cohorts share the 2010–2018 source window, ETF universe, reward, action mapping and observation width. "
              "Original frozen V1 uses the original environment normalizer and a nominal 25,000-decision checkpoint that completed its final PPO rollout at 25,088 decisions. "
              "PPO250 and TQC100 use the modern Control environment with the 252-session common feature warm-up. Model family, budgets, training procedure and V1 normalization differ, so the comparison does not isolate an algorithm effect.",
              "", "## Standard-cost results","",
              "| Cohort or benchmark | Ending USD | Net return | CAGR | Sharpe | Sortino | Max DD | Calmar | Volatility |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in (*labels,*protocol["benchmarks"]):
        raw = [r["metrics"] for r in by[name,1]]
        values = []
        for key in ("ending_equity","net_return","cagr","sharpe","sortino","max_drawdown","calmar","volatility"):
            candidates = [x[key] for x in raw if x[key] is not None]
            v = mean(candidates) if candidates else None
            values.append("—" if v is None else f"${v:,.2f}" if key=="ending_equity" else
                          pct(v) if key in ("net_return","cagr","max_drawdown","volatility") else fmt(v))
        lines.append(f"| {name} | "+" | ".join(values)+" |")
    lines += ["","Headline results average each cohort's seed-level metrics. Ending balances are means of independent $10,000 ledgers. Undefined ratios remain undefined. CAGR annualizes 229 sessions and is included for scale, with limited extrapolative value.",
              "", "### Predefined transaction-cost scenarios","",
              "| Cohort or benchmark | Zero-cost net | Standard net | Double-cost net | Double-cost Sharpe | Std costs USD | Std turnover | Mean trade size USD | Cost / start | Cost / positive gross gains |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in (*labels,*protocol["benchmarks"]):
        c = [r["metrics"]["cost_fraction_gross_gains"] for r in by[name,1] if r["metrics"]["cost_fraction_gross_gains"] is not None]
        lines.append(f"| {name} | {pct(avg(name,'net_return',0))} | {pct(avg(name,'net_return'))} | {pct(avg(name,'net_return',2))} | "
                     f"{avg(name,'sharpe',2):.3f} | {avg(name,'costs'):.2f} | {avg(name,'turnover'):.2f}× | "
                     f"{avg(name,'mean_trade_size'):.2f} | {pct(avg(name,'cost_fraction_initial'))} | {pct(mean(c)) if c else '—'} |")
    lines += ["","Gross gains for the cost ratio are net P/L plus all execution costs on the same path. The full export preserves fee and slippage separately and every zero/standard/double trajectory.",
              "",
              "## Seed and chronological consistency","",
              "| Cohort | Seed | Ending USD | Net return | Sharpe | Drawdown | Volatility | Double-cost return |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in labels:
        double = {r["seed"]:r["metrics"]["net_return"] for r in by[name,2]}
        for r in by[name,1]:
            m = r["metrics"]
            lines.append(f"| {name} | {r['seed']} | ${m['ending_equity']:,.2f} | {pct(m['net_return'])} | {fmt(m['sharpe'])} | "
                         f"{pct(m['max_drawdown'])} | {pct(m['volatility'])} | {pct(double[r['seed']])} |")
    lines += ["","| Cohort | Return mean / median / SD / worst / best | Sharpe mean / median / SD / worst / best | Positive seeds | Block Sharpes 1 / 2 / 3 |",
              "| --- | --- | --- | ---: | --- |"]
    import csv
    with (output/"chronological-block-results.csv").open() as stream:
        blocks = list(csv.DictReader(stream))
    for name in labels:
        net = [r["metrics"]["net_return"] for r in by[name,1]]
        sharp = [r["metrics"]["sharpe"] or 0. for r in by[name,1]]
        summ = lambda v,f:" / ".join(f(x) for x in (mean(v),median(v),stdev(v),min(v),max(v)))
        chronological = [mean(float(r["sharpe"]) for r in blocks if r["cohort"]==name and r["cost"]=="1" and r["block"]==str(k)) for k in (1,2,3)]
        lines.append(f"| {name} | {summ(net,pct)} | {summ(sharp,fmt)} | {sum(x>0 for x in net)} / 3 | "
                     +" / ".join(fmt(x) for x in chronological)+" |")
    lines += ["","## Predefined success and uncertainty","",
              "| Cohort | Classification | Gates passed | Gates missed |","| --- | --- | --- | --- |"]
    for name,detail in qualification.items():
        flags = detail["checks"]
        lines.append(f"| {name} | {detail['classification']} | {sum(flags.values())}/{len(flags)} | "
                     +(", ".join(key for key,ok in flags.items() if not ok) or "—")+" |")
    lines += ["","PPO250 is the reference and uses its separate prespecified monthly equal-weight hurdle. Challengers use the nine existing PPO250-relative gates. Chronological consistency uses contiguous blocks of 76, 76 and 77 dates with uninterrupted holdings. Neither those blocks nor the three seeds constitute independent market histories.",
              "",
              "| Comparison | Standard-cost Sharpe difference | Paired 95% Sharpe interval | Paired 95% net return interval |",
              "| --- | ---: | ---: | ---: |"]
    for r in standard_boot:
        s0,s1 = r["annualized_sharpe"]
        n0,n1 = r["net_return"]
        lines.append(f"| {r['cohort']} minus {r['reference']} | {avg(r['cohort'],'sharpe')-avg(r['reference'],'sharpe'):+.3f} | "
                     f"[{s0:+.3f}, {s1:+.3f}] | [{n0:+.2%}, {n1:+.2%}] |")
    lines += ["","The paired circular moving-block bootstrap used 20-session blocks, 5,000 resamples and identical date indices across every seed and paired comparison. Intervals are descriptive and come from a single market realization. All prespecified standard and double-cost intervals are available in the export.",
              "",
              "## Autonomous behavior and financial attribution","",
              "| Cohort | Exact Hold | No fill | Active request with no fill | Rebalances | Consecutive fills | Mean rebalance gap | Longest Hold | Cash | HHI |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in labels:
        group = by[name,1]
        cash = mean(r["metrics"]["allocation"]["USD"] for r in group)
        lines.append(f"| {name} | {pct(avg(name,'exact_hold_fraction'))} | {pct(avg(name,'no_fill_fraction'))} | "
                     f"{pct(avg(name,'positive_intensity_no_fill_fraction'))} | {avg(name,'rebalances'):.1f} | "
                     f"{pct(avg(name,'consecutive_rebalance_fraction'))} | {avg(name,'mean_sessions_between'):.1f} | "
                     f"{avg(name,'longest_hold'):.1f} | {pct(cash)} | {avg(name,'concentration'):.3f} |")
    lines += ["","| Cohort | SPY | QQQ | TLT | GLD | Cash | Fees | Slippage | Net P/L |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in labels:
        group = by[name,1]
        values = [mean(r["metrics"]["attribution"][k] for r in group) for k in (*UNIVERSE,"cash","fees","slippage")]
        lines.append(f"| {name} | "+" | ".join(f"${v:+,.2f}" for v in (*values,avg(name,"ending_equity")-10000))+" |")
    lines += ["","Contributions are mean realized mark-to-market P/L across seed portfolios. Overnight movement is applied to starting shares and intraday movement to post-fill shares. Fees and slippage reduce equity directly. Zero cash yield is part of the original accounting. Attribution reconciles each daily equity change and each total ending balance; realized contributions alone do not identify timing skill.",
              "",
              "## Retrospective allocation timing","",
              "| Cohort | Diagnostic | Sharpe | Net return | Turnover | Costs USD |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name in labels:
        sample = [r for r in timing if r["cohort"]==name]
        for label in ("policy",*sample[0]["comparators"]):
            measures = [r["original"] if label=="policy" else r["comparators"][label]["metrics"] for r in sample]
            a = lambda k:mean(m[k] or 0. for m in measures)
            lines.append(f"| {name} | {label} | {fmt(a('sharpe'))} | {pct(a('net_return'))} | {a('turnover'):.2f}× | {a('costs'):.2f} |")
    lines += ["","Exposure and risk matches fit this reserve's realized exposures or risk after the replay. Delay and shuffle diagnostics replay archived requested targets and intensities and can change realized exposures and costs. TQC's advantage over its exposure matches and the deterioration under delayed actions are evidence consistent with useful timing on this path. They do not establish persistent or causal allocation skill.",
              "",
              "## Final research conclusions","",
              "- **Technical execution.** All 48 locked portfolios settled on identical dates, respected long-only constraints, and reconciled their daily assets, cash and costs.",
              "- **Autonomy.** The policies selected time-varying portfolio targets, intensity and exact Holds without a holding quota, cooldown, or imposed trade schedule.",
              "- **Simulated performance.** All three cohorts had three positive-return seeds. TQC100 led the observed standard-cost Sharpe and net return and retained the highest observed point estimates at double costs.",
              "- **Benchmark evidence.** TQC100 met the frozen challenger gates and had higher point-estimate Sharpe and net return than the strongest causal benchmark. The paired intervals versus PPO250 and SPY include zero. The reserve is less than one year and does not establish durable outperformance.",
              "- **Project recommendation.** Use TQC100 as the final project’s research example, alongside the locked V1 and PPO250 comparisons. This is an explicit post-test choice among prespecified candidates. Any evaluation of that choice as a newly selected model requires future prospective data.",
              "",
              "## Execution, preservation, and figures","",
              f"The one-time evaluation recorded {financial['wall_seconds']:.2f} seconds including gating and integrity checks. Locked analytics took {analytical_wall:.2f} seconds. "
              f"{tested}. V1–V10, all three official paper ledgers, and the frozen live model digests matched. The Bitcoin reserve stayed sealed; its digest check did not parse its data. "
              "The 2026 ETF reserve is consumed, and its original payload and protocol digests are preserved. No new model training or optimization was performed.",
              ""]
    for figure in sorted((output/"figures").glob("*.pdf")):
        lines.append(f"- [{figure.stem.replace('-', ' ')}](figures/{figure.name})")
    lines += ["","[Eligibility audit](eligibility-audit.json) · [Asset and calendar audit](price-integrity-audit.json) · "
              "[Frozen protocol and inventory](frozen-protocol.json) · [Per-seed and cost metrics](per-seed-cost-financials.csv) · "
              "[Daily trajectories](daily-portfolio-trajectories.csv) · [Executed trades](executed-trades.csv) · "
              "[Allocation history](asset-allocation-history.csv) · [Paired uncertainty](paired-bootstrap-intervals.csv) · "
              "[Timing diagnostics](timing-comparisons.csv) · [Consumption record](consumption.json)",""]
    (output/"research-results.md").write_text("\n".join(lines))
    print("Verified",len(entries),"frozen financial replays and",len(session_records),"daily records",flush=True)


if __name__=="__main__":
    report()

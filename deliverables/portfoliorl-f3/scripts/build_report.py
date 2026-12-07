"""Render source Markdown, companion sheets and print-ready HTML."""
import html
import json
import re

import markdown
import pandas as pd

from audit import HERE,DATA,TABLES

TITLE="PortfolioRL: Autonomous ETF Portfolio Management Using Deep Reinforcement Learning"
index={a["number"]:a for a in json.loads((HERE/"figure-inventory.json").read_text())}
w=pd.read_csv(TABLES/"research-workload.csv")
p=pd.read_csv(TABLES/"v11-cohorts.csv")
p1=p[p.cost==1].set_index("cohort")
p2=p[p.cost==2].set_index("cohort")
p0=p[p.cost==0].set_index("cohort")
q=pd.read_csv(TABLES/"per-seed-cost-financials.csv")
pct=lambda x:"—" if pd.isna(x) else f"{x:.2%}"
f3=lambda x:"—" if pd.isna(x) else f"{x:.3f}"


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+" --- |"*len(headers),
                      *["| "+" | ".join(str(x) for x in line)+" |" for line in rows]])


def figure(match):
    v=index[int(match[1])]
    return f"![{v['title']}]({v['svg']})\n\n*Figure {v['number']}. {v['title']}. See the [figure provenance inventory](figure-inventory.json).*"


source=(HERE/"scripts/report-source.md").read_text()
pages=source.split("<!--page-->")
contents=[]
for i,page in enumerate(pages[2:],3):
    for line in page.splitlines():
        if line.startswith("## "):
            heading=line.removeprefix("## ").strip()
            contents.append(f"| {heading} | {i} |")
toc="| Section | Page |\n| --- | ---: |\n"+"\n".join(contents)

panel=table(["Cohort or benchmark","Ending equity","Zero net","Std net","Double net","Sharpe","Max DD","Ann. vol."],[
    (n,f"${r.ending_equity:,.2f}",pct(p0.loc[n,"net_return"]),pct(r.net_return),pct(p2.loc[n,"net_return"]),f3(r.sharpe),pct(r.max_drawdown),pct(r.volatility))
    for n,r in p1.iterrows()])
seeds=table(["Cohort","Seed","Ending equity","Net","Sharpe","CAGR","Sortino","Max DD"],[
    (r.cohort,int(r.seed),f"${r.ending_equity:,.2f}",pct(r.net_return),f3(r.sharpe),pct(r.cagr),f3(r.sortino),pct(r.max_drawdown))
    for r in q[(q.cost==1)&q.seed.notna()].itertuples()])
patience=table(["Cohort","Hold","No fill","Active/no fill","Fills/session","Consecutive fills","Mean gap","Mean max Hold","Turnover","Cash"],[
    (n,pct(r.exact_hold_fraction),pct(r.no_fill_fraction),pct(r.positive_intensity_no_fill_fraction),pct(r.rebalances/229),pct(r.consecutive_rebalance_fraction),
     f"{r.mean_sessions_between:.1f} d",f"{r.longest_hold:.1f} d",f"{r.turnover:.2f}×",pct(q[(q.cost==1)&(q.cohort==n)].weight_USD.mean()))
    for n,r in p1.loc[["V1-frozen","PPO250","TQC100"]].iterrows()])
t=pd.read_csv(TABLES/"timing-comparisons.csv")
timing=table(["TQC replay","Sharpe","Net return","Turnover"],[("Actual policy",f3(p1.loc["TQC100","sharpe"]),pct(p1.loc["TQC100","net_return"]),f"{p1.loc['TQC100','turnover']:.2f}×")]+[
    (n,f3(r.sharpe),pct(r.net_return),f"{r.turnover:.2f}×")
    for n,r in t[t.cohort=="TQC100"].groupby("diagnostic",sort=False)[["sharpe","net_return","turnover"]].mean().iterrows()])
work=table(["Version","New trajectories","Continued","Train decisions","Optimizer calls","Eval paths","Eval decisions"],[
    (f"V{r.version}",r.new_trajectories,r.continued_from_prior_phase,f"{r.training_decisions:,}",f"{r.optimizer_steps:,}",f"{r.evaluation_replays:,}",f"{r.evaluation_decisions:,}") for r in w.itertuples()
]+[("Total",*[f"{w[k].sum():,}" for k in ("new_trajectories","continued_from_prior_phase","training_decisions","optimizer_steps","evaluation_replays","evaluation_decisions")])])
for token,value in dict(TOC=toc,PANEL=panel,SEEDS=seeds,PATIENCE=patience,TIMING=timing,WORKLOAD=work).items():
    source=source.replace("{{"+token+"}}",value)
source=re.sub(r"\{\{FIG:(\d+)\}\}",figure,source)
(HERE/"research-report.md").write_text(source)

progress=(DATA/"progression.csv").read_text()
chunks=re.split(r"(?=^### V\d+ · )",source,flags=re.M)
entries=[]
for chunk in chunks[1:]:
    entry=chunk.split("\n\n<!--page-->")[0]
    entry=re.split(r"\n\n(?:\[Original V1|!\[|##\s)",entry)[0]
    entries.append(entry.strip())
(HERE/"research-progression.md").write_text("# PortfolioRL research progression\n\nDevelopment comparisons and held-out outcomes are identified in each version.\n\n"+"\n\n".join(entries)+"\n")

summary=f"""# PortfolioRL executive summary

**Autonomous ETF portfolio management using deep reinforcement learning**

PortfolioRL is an experimental paper-trading system that allocates among four ETFs and cash. It uses completed daily data and current holdings to request the next move. The simulator executes any request at the next eligible exchange open with explicit fees and slippage. The agent can choose to Hold without a mandatory waiting period.

**Engineering outcome.** Eleven versions investigated observation features, reward design, model architecture, replay-based algorithms, forecasting and ensembles. The audited registered ETF program includes {w.new_trajectories.sum():,} new training trajectories and {w.training_decisions.sum():,} training decisions. The selected V8 TQC cohort uses three fixed seeds, 50 observations, twin quantile critics and a 100,000-transition replay buffer.

### Locked 2026 evaluation · 229 XNYS sessions

{table(["Cohort or benchmark","Net return","Sharpe","Max drawdown","Double cost"],[(n,pct(p1.loc[n,"net_return"]),f3(p1.loc[n,"sharpe"]),pct(p1.loc[n,"max_drawdown"]),pct(p2.loc[n,"net_return"])) for n in ("V1-frozen","PPO250","TQC100","SPY buy and hold")])}

TQC passed all nine frozen challenger gates. The 95% paired interval for its Sharpe advantage over PPO250 was **−0.359 to +0.776**; the SPY interval also included zero. Three seeds used the same market period. Operational feature lookback overlapped the reserve, and the audit found no documented reserve-outcome optimization. The TQC recommendation is a post-test choice. Durable market outperformance remains unestablished.

### Demonstrate the application

From the repository root, run `python scripts/run_app.py --offline` in the project environment and open localhost:8518. Use the recorded V11 prices, equity and trade markers to demonstrate the system without a market feed. The normal launcher opens separate $10,000 TQC paper sessions with delayed monitoring and a daily decision cadence. First decisions were queued during closed-market tests; live-session fill settlement remains unverified.

[Research report](research-report.md) · [Technical specification](technical-specification.md) · [Repository README](../../README.md)
"""
(HERE/"executive-summary.md").write_text(summary)
tech=f"""# PortfolioRL technical specification

**Selected configuration:** V8 TQC100k, seeds 42, 123 and 456; 100,352 environment decisions per policy; 100,000-transition replay buffer.

| Component | Verified specification |
| --- | --- |
| Observation and action | 50 inputs: 4 × 10 standardized market features + 10 native portfolio fields; six bounded actor signals |
| Actor | 50 → 64 → 64, tanh, separate six-dimensional mean and log-standard-deviation heads; 8,204 parameters |
| Critics | Two 56 → 64 → 64 → 15 tanh quantile networks; 17,566 parameters together |
| Target copies | 17,566 copied weights; 30 pooled quantiles, drop upper four |
| Trainable parameters | 25,770 online network weights plus separately optimized log temperature |
| Optimization | Adam 0.0003, β=(0.9,0.999), ε=10⁻⁸; γ=0.995, Polyak τ=0.005 |
| Update schedule | Learning starts at 2,048 decisions; batch 128; one cycle per four decisions, 24,576 cycles; target update every cycle |
| Entropy | Automatic coefficient initialized at 0.1; target entropy −6 |
| Execution | SPY, QQQ, TLT, GLD and USD; $10,000; fractional long-only; prior close then next open; 2.5 bp fees + 2.5 bp slippage |
| Reward | 100 ln(E′/E) − 0.1152814100828903 × gross turnover; zero extra drawdown or relative-market penalty |
| Training data | Original ETF source window January 4, 2010–December 31, 2018 for the selected fold; training-only moments |
| Evaluation | January 2–November 30, 2026; 229 XNYS sessions; 48 registered paths including all three cost scenarios |
| Stack and hardware evidence | Python 3.14.7 / arm64 finalization host; CPU training recorded by V8; Stable-Baselines3 and sb3-contrib 2.9.2, NumPy/Pandas, PyTorch, Gymnasium, exchange-calendars, Streamlit and Plotly. Exact training CPU SKU is unrecorded. |

**Action.** Simplex projection produces target weights from the first five outputs. Intensity is the positive part of the sixth; zero is exact Hold. The deterministic policy uses the tanh-squashed actor mean. Only the actor is required for inference.

**Result.** Mean final equity $10,932.89, 9.33% net, 0.670 Sharpe, 11.73% maximum drawdown and 8.31% net at double costs. The result and recommendation use cohort means. The 95% paired Sharpe interval versus PPO250 includes zero.

The [locked protocol and inventory](../../runs/etf_v11/independent/frozen-protocol.json) contain every checkpoint and normalizer hash. [Reproduction scripts](README.md) regenerate reports and figures from saved artifacts without reopening the consumed reserve.
"""
(HERE/"technical-specification.md").write_text(tech)
CSS="""
@page {size: A4; margin: 16mm 17mm 17mm}
body{font:10pt/1.36 'Helvetica Neue',Arial,sans-serif;color:#18283a;margin:0}
.sheet:not(:last-child){break-after:page}
h1{font-size:31pt;line-height:1.12;margin:.4em 0 .9em;color:#193756}
h2{font-size:18pt;border-bottom:1px solid #bad3d1;padding-bottom:5pt;margin:0 0 10pt}
h3{font-size:12pt;margin:12pt 0 4pt}
p{margin:0 0 6.5pt}
a{color:#175787;text-decoration:none}
img{display:block;max-width:100%;max-height:68mm;margin:7pt auto 3pt}
img[alt="TQC allocation history"],img[alt="Eleven versions of PortfolioRL research"]{max-height:78mm}
.sheet:first-child h1{max-width:153mm;margin-top:25mm}
table{width:100%;border-collapse:collapse;margin:6pt 0 9pt;font-size:8.25pt;line-height:1.23}
th,td{padding:3.2pt 4pt;text-align:left;border-bottom:1px solid #d1dce5}
th{background:#eaf2f6;color:#16334e}
tr:nth-child(even){background:#f7f9fb}
ul,ol{padding-left:17pt}
pre{background:#eef3f7;padding:7pt}
code{font-size:8.5pt;word-break:break-word}
em{color:#43566b;font-size:9pt}
"""
for filename in ("research-report","executive-summary","technical-specification","research-progression"):
    content=(HERE/f"{filename}.md").read_text()
    sections=[]
    for block in content.split("<!--page-->"):
        rendered=markdown.markdown(block,extensions=["tables","fenced_code"])
        sections.append(f'<section class="sheet">{rendered}</section>')
    css=CSS
    import os
    (HERE/f"{filename}.html").write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>'+html.escape(filename.replace("-"," ").title())+"</title><style>"+css+"</style></head><body>"+"".join(sections)+"</body></html>")
print("Prepared report and companion sheets")

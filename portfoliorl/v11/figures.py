"""Publication-readable plots from the saved one-time reserve panel."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cryptorl.etf.data import UNIVERSE
from portfoliorl.v10.inventory import read
from portfoliorl.v11.analysis import open_replay
from portfoliorl.v11.protocol import OUTPUT,locked

COLORS = {"V1-frozen":"#426586","PPO250":"#006b58","TQC100":"#ad4d23","SPY buy and hold":"#69418c",
          "QQQ buy and hold":"#826531","Monthly equal weight":"#67717b","Monthly momentum":"#cd627e",
          "Equal buy and hold":"#739aa2","Monthly 60-40":"#2b5fbd","Cash":"#767676"}
DARK = "#1c2835"


def plot(output=OUTPUT):
    protocol,_ = locked(output)
    result = read(output/"financial-results.json")["results"]
    timing = read(output/"timing-diagnostics.json")
    traces = {(r["cohort"],r["seed"],r["cost"]):open_replay(output,r) for r in result}
    stats = {(r["cohort"],r["seed"],r["cost"]):r["metrics"] for r in result}
    labels = list(dict.fromkeys(r["cohort"] for r in protocol["panel"]))
    all_strategies = (*labels,*protocol["benchmarks"])
    seeds = protocol["seeds"]
    dates = pd.DatetimeIndex([r["date"] for r in traces[labels[0],seeds[0],1]])
    path = output/"figures"
    path.mkdir(exist_ok=True)
    files = []
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":DARK,"xtick.color":DARK,
                         "ytick.color":DARK,"axes.titleweight":"semibold","axes.edgecolor":"#c0c8d0",
                         "figure.facecolor":"white","grid.color":"#dce3ea"})
    def start(title,y=None,dated=False):
        fig,ax = plt.subplots(figsize=(10.5,5),layout="constrained")
        ax.set_title(title,loc="left",fontsize=14)
        if y:
            ax.set_ylabel(y)
        ax.grid(axis="y",alpha=.65)
        ax.set_axisbelow(True)
        if dated:
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        return fig,ax

    def save(fig,name):
        fig.savefig(path/f"{name}.png",dpi=170)
        fig.savefig(path/f"{name}.pdf")
        plt.close(fig)
        files.append(name)

    def curves(label,field):
        return np.asarray([[r[field] for r in traces[label,s,1]] for s in (seeds if label in labels else (None,))])

    fig,ax = start("Standard-cost equity by cohort","USD",True)
    for label in labels:
        x = curves(label,"equity")
        ax.plot(dates,x.mean(axis=0),label=label,color=COLORS[label],linewidth=2)
        ax.fill_between(dates,x.min(axis=0),x.max(axis=0),color=COLORS[label],alpha=.11)
    ax.axhline(10000,color="#777777",lw=.7,linestyle=":")
    ax.legend(frameon=False,loc="best",title="Mean line, seed range shaded")
    save(fig,"01-cohort-equity")

    fig,ax = start("Equity versus registered causal benchmarks","USD",True)
    for label in all_strategies:
        ax.plot(dates,curves(label,"equity").mean(axis=0),label=label,color=COLORS[label],
                lw=2 if label in labels else .9,alpha=1 if label in labels else .75,
                linestyle="-" if label in labels else "--")
    ax.legend(ncols=3,frameon=False,fontsize=8)
    save(fig,"02-benchmark-equity")

    fig,ax = start("Standard-cost drawdown by cohort","Drawdown (%)",True)
    for label in labels:
        a = 100*curves(label,"drawdown")
        ax.plot(dates,a.mean(axis=0),color=COLORS[label],label=label,lw=2)
        ax.fill_between(dates,a.min(axis=0),a.max(axis=0),color=COLORS[label],alpha=.1)
    ax.legend(frameon=False)
    save(fig,"03-drawdown")

    fig,axs = plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    fig.suptitle("Standard-cost performance by fixed training seed",x=.014,ha="left",weight="semibold")
    for ax,key,scale,title in zip(axs,("net_return","sharpe"),(100,1),("Net return (%)","Annualized Sharpe")):
        for j,label in enumerate(labels):
            vals = [scale*(stats[label,s,1][key] or 0) for s in seeds]
            ax.bar(np.arange(3)+(j-1)*.23,vals,.21,label=label,color=COLORS[label])
        ax.set_xticks(range(3),seeds)
        ax.set_title(title,loc="left")
        ax.grid(axis="y",alpha=.6)
        ax.set_axisbelow(True)
    axs[1].legend(frameon=False)
    save(fig,"04-per-seed")

    fig,axs = plt.subplots(3,1,sharex=True,figsize=(10.5,7.4),layout="constrained")
    fig.suptitle("Average allocation across the three fixed seeds",x=.014,ha="left",weight="semibold")
    alloc_colors = ["#3677b0","#4bad9b","#d4a045","#9e638b","#dfe6ed"]
    for ax,label in zip(axs,labels):
        weights = 100*curves(label,"weights").mean(axis=0)
        ax.stackplot(dates,weights.T,labels=(*UNIVERSE,"Cash"),colors=alloc_colors)
        ax.set_ylim(0,100)
        ax.set_ylabel(f"{label}\n(%)")
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axs[0].legend(ncols=5,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.37))
    save(fig,"05-allocation-history")

    fig,ax = start("Cash exposure from recorded portfolio marks","Average cash (%)",True)
    for label in labels:
        x = 100*curves(label,"weights")[:,:,4]
        ax.plot(dates,x.mean(axis=0),color=COLORS[label],label=label,lw=1.8)
        ax.fill_between(dates,x.min(axis=0),x.max(axis=0),color=COLORS[label],alpha=.09)
    ax.legend(frameon=False)
    save(fig,"06-cash-exposure")

    seed = seeds[0]
    fig,axs = plt.subplots(3,1,figsize=(10.5,7),sharex=True,layout="constrained")
    fig.suptitle(f"Executed ETF buys and sells, fixed seed {seed}",x=.014,ha="left",weight="semibold")
    for ax,label in zip(axs,labels):
        trace = traces[label,seed,1]
        found = {(symbol,side):[] for symbol in UNIVERSE for side in ("Buy","Sell")}
        for r in trace:
            for trade in r["trades"]:
                found[trade["symbol"],trade["side"]].append(pd.Timestamp(r["date"]))
        for i,symbol in enumerate(UNIVERSE):
            for side,marker,color in (("Buy","^","#007e68"),("Sell","v","#b4472a")):
                d = found[symbol,side]
                ax.scatter(d,np.full(len(d),i),marker=marker,color=color,s=12,
                           label=side if i==0 else None,alpha=.8)
        ax.set_yticks(range(4),UNIVERSE)
        ax.set_title(label,loc="left",fontsize=11)
        ax.grid(axis="x",alpha=.5)
    axs[0].legend(frameon=False,ncols=2)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save(fig,"07-actual-trade-markers")

    fig,axs = plt.subplots(2,1,figsize=(10.5,6.6),sharex=True,layout="constrained")
    fig.suptitle("Cumulative turnover and execution costs at standard fees",x=.014,ha="left",weight="semibold")
    for ax,key,label_text in zip(axs,("turnover","costs"),("Turnover (× equity)","Execution costs (USD)")):
        for label in labels:
            ax.plot(dates,np.cumsum(curves(label,key).mean(axis=0)),color=COLORS[label],label=label,lw=1.8)
        ax.grid(axis="y",alpha=.6)
        ax.set_ylabel(label_text)
    axs[0].legend(frameon=False)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save(fig,"08-turnover-and-cost")

    fig,ax = start("Policy requests and actual settlement","Share of sessions (%)")
    for i,key in enumerate(("exact_hold_fraction","no_fill_fraction","positive_intensity_no_fill_fraction")):
        ax.bar(np.arange(3)+(i-1)*.23,[100*np.mean([stats[n,s,1][key] for s in seeds]) for n in labels],
               .21,label=("Exact Hold","Actual no fill","Positive request without fill")[i],
               color=("#426586","#4bad9b","#d4a045")[i])
    ax.set_xticks(range(3),labels)
    ax.legend(frameon=False)
    save(fig,"09-hold-and-settlement")

    fig,ax = start("Zero-, standard-, and double-cost net returns","Mean seed net return (%)")
    for label in labels:
        x = [100*np.mean([stats[label,seed,c]["net_return"] for seed in seeds]) for c in (0,1,2)]
        ax.plot(range(3),x,marker="o",color=COLORS[label],label=label,linewidth=2)
    ax.set_xticks(range(3),("Zero","Standard","Double"))
    ax.legend(frameon=False)
    save(fig,"10-cost-scenarios")

    fig,ax = start("Standard-cost risk–return comparison","Net return (%)")
    ax.set_xlabel("Annualized volatility (%)")
    for label in all_strategies:
        suite = [stats[label,seed,1] for seed in (seeds if label in labels else (None,))]
        x,y = [100*np.mean([s[key] for s in suite]) for key in ("volatility","net_return")]
        ax.scatter(x,y,label=label,color=COLORS[label],marker="o" if label in labels else "s",s=58)
    ax.legend(frameon=False,ncols=2,fontsize=8)
    save(fig,"11-risk-return")

    fig,ax = start("Allocation timing diagnostics at standard costs","Mean seed Sharpe")
    names = ["Policy",*timing[0]["comparators"]]
    for j,label in enumerate(labels):
        suite = [r for r in timing if r["cohort"]==label]
        values = [np.mean([(r["original"] if name=="Policy" else r["comparators"][name]["metrics"])["sharpe"] or 0 for r in suite])
                  for name in names]
        ax.bar(np.arange(len(names))+(j-1)*.23,values,.21,label=label,color=COLORS[label])
    ax.set_xticks(range(len(names)),names,rotation=38,ha="right")
    ax.legend(frameon=False)
    save(fig,"12-allocation-timing")
    return files


if __name__=="__main__":
    print("Generated",len(plot()),"research figures in PNG and PDF",flush=True)

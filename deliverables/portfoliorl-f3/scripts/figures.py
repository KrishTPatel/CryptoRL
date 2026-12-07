"""Generate all F3 figures from archive-derived and registered inputs."""
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from audit import HERE,ROOT,DATA,TABLES,dump,sha

OUT=HERE/"figures"
BLUE="#2c629a"; GREEN="#00796b"; ORANGE="#bb542b"; GRAY="#687889"; INK="#17283d"
colors={"V1-frozen":BLUE,"PPO250":"#694e97","TQC100":GREEN,"SPY buy and hold":ORANGE}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.titleweight":"bold","axes.labelcolor":INK,
                     "text.color":INK,"svg.fonttype":"none","pdf.fonttype":42})
spec={
1:("Reinforcement learning feedback loop",["Completed close\nmarket and account","Policy\ntarget and intensity","Next-open\nexecution","Close mark\nreward and next state"]),
2:("PortfolioRL system architecture",["Completed bars\nXNYS and OHLC checks","Frozen features\ntraining moments","Deterministic TQC\n6 signals","Paper execution\nlocked ledger","Streamlit\nmonitor + replay"]),
3:("Final TQC network architecture",["Actor input\n50 features","Actor trunk\n64 tanh → 64 tanh","Mean and log σ\n6 outputs each","Critic input\n50 state + 6 action","Two critics\n64 → 64 → 15 each","Target mixture\n30 → retain 26"]),
4:("TQC at a glance",["State\nmarket + holdings","Actor\nchoose allocation","Twin critics\nlearn reward quantiles","Truncate high tail\ntrain conservatively"]),
5:("Observation and execution timeline",["Session t close\nobserve completed data","After close\ndeterministic decision","Session t+1 open\nsell then buy; book costs","Session t+1 close\nmark equity; compute reward"]),
26:("Observation architecture",["SPY · QQQ · TLT · GLD\n10 market fields each","40 normalized fields\ntraining-fold statistics","10 account fields\nweights, return, risk, activity","50 inputs\nactor and critics"])}
ref={
1:["cryptorl/etf/env.py"],2:["docs/final-portfoliorl.md","portfoliorl/application/paper.py"],3:["runs/etf_v8/development/runs/TQC-base-buffer100k/seed42-2019-21/settings.json","docs/final-portfoliorl.md"],
4:["portfoliorl/v8/training.py"],5:["cryptorl/etf/env.py","runs/etf_v11/independent/frozen-protocol.json"],
6:["runs/etf/dataset.json","portfoliorl/v2/protocol.py","runs/etf_v11/independent/frozen-protocol.json"],
7:["source-data/progression.csv",*[f"runs/etf_v{i}/development/research-results.md" for i in range(2,11)],"runs/etf/development/results.json","runs/etf_v11/independent/research-results.md"],
8:["tables/research-workload.csv","source-data/training-ledger.csv"],
9:["source-data/algorithm-development.csv","runs/etf_v8/development/results.json"],
26:["cryptorl/etf/env.py","portfoliorl/v2/features.py","cryptorl/etf/frozen/feature_processor.py.snapshot"]}
for i in (10,14,17,18,19):ref[i]=["source-data/daily-portfolio-trajectories.csv","runs/etf_v11/independent/financial-results.json"]
for i in (11,12,13,15,20,21,24):ref[i]=["tables/v11-cohorts.csv","tables/per-seed-cost-financials.csv"]
ref[16]=["tables/per-seed-cost-financials.csv"]
ref[19].append("source-data/executed-trades.csv")
ref[22]=["tables/timing-comparisons.csv"]
ref[23]=["tables/paired-bootstrap-intervals.csv","runs/etf_v11/independent/paired-bootstrap.json"]
shots=sorted((ROOT/"docs/screenshots/final").glob("*.png"))
ref[25]=[str(p.relative_to(ROOT)) for p in shots]
catalog=[]


def name(n,title):
    return f"{n:02d}-"+"-".join(title.lower().replace("–","-").replace("/"," ").split())


def save(fig,n,title):
    stem=name(n,title)
    fig.savefig(OUT/(stem+".png"),dpi=240,facecolor="white",bbox_inches="tight")
    fig.savefig(OUT/(stem+".svg"),facecolor="white",bbox_inches="tight")
    plt.close(fig)
    catalog.append({"number":n,"title":title,"png":"figures/"+stem+".png","svg":"figures/"+stem+".svg","sources":ref[n]})


def ax(title,size=(10,4.6),ylabel=None):
    f,a=plt.subplots(figsize=size,layout="constrained")
    a.set_title(title,loc="left",fontsize=15,pad=12)
    if ylabel:a.set_ylabel(ylabel)
    a.grid(axis="y",alpha=.23)
    a.set_axisbelow(True)
    return f,a


def diagram(n,title,labels):
    f,a=ax(title,(11,2.65 if n!=3 else 4))
    a.set_axis_off()
    multi=n==3
    w=.145 if n==2 else .205 if len(labels)==4 else .25
    for j,label in enumerate(labels):
        x=.035+(j%3 if multi else j)*(.33 if multi else .195 if n==2 else .247)
        y=.60 if multi and j<3 else .24 if multi else .40
        a.add_patch(FancyBboxPatch((x,y),w,.22,boxstyle="round,pad=.015",facecolor="#eaf4f2" if j%2 else "#e9eff8",edgecolor="#a4b5ca"))
        a.text(x+w/2,y+.11,label,ha="center",va="center",fontsize=10)
        if j<len(labels)-1 and (not multi or j!=2):
            a.annotate("",(x+(.33 if multi else .195 if n==2 else .247)-.015,y+.11),(x+w+.01,y+.11),arrowprops=dict(arrowstyle="->",color=GRAY,lw=1.5))
    if n==1:
        a.annotate("Reward and updated holdings feed the next observation",(.12,.32),(.87,.32),
                   va="top",ha="right",arrowprops=dict(arrowstyle="->",connectionstyle="arc3,rad=-.35",color=GREEN))
    if n==3:a.text(.50,.08,"Actor proposes a bounded action. Critics evaluate state–action pairs during training.",ha="center")
    if n==2:a.text(.50,.14,"Delayed monitoring quotes and read-only V11 replay enter Streamlit separately.",ha="center")
    save(f,n,title)


for i,(t,labels) in spec.items():diagram(i,t,labels)

title="Chronological data splits"
f,a=ax(title,(10,3.3))
for i,(x,w,label,col) in enumerate([(2010,5,"2015–16 train",BLUE),(2010,7,"2017–18 train",BLUE),(2010,9,"2019–21 train",BLUE),(2022,4,"2022–25 PPO test",GRAY),(2026,.92,"2026 reserve",GREEN)]):
    a.barh(i,w,left=x,color=col,height=.42)
    if i<3:a.barh(i,2 if i<2 else 3,left=x+w,color="#a4c7dc",height=.42)
a.set_yticks(range(5),["Fold A","Fold B","Fold C","Frozen V1 test","V11 evaluation"])
a.invert_yaxis()
a.set_xticks([2010,2015,2017,2019,2022,2026])
a.set_xlim(2009.8,2027)
a.set_xlabel("Calendar year · dark blue training, light blue development")
save(f,6,title)
progress=pd.read_csv(DATA/"progression.csv")
title="Eleven versions of PortfolioRL research"
f,a=ax(title,(11,6))
a.set_axis_off()
for j,r in progress.iterrows():
    y=.94-j*.082
    a.text(.02,y,str(r.version),color=GREEN,weight="bold")
    a.text(.09,y,r.focus,weight="bold")
    a.text(.39,y,r.evidence)
save(f,7,title)
w=pd.read_csv(TABLES/"research-workload.csv")
t="Cumulative registered training decisions"
f,a=ax(t,ylabel="Environment decisions (millions)")
a.plot(w.version,w.cumulative_decisions/1e6,"o-",color=GREEN,lw=2.5)
a.set_xticks(w.version,[f"V{n}" for n in w.version])
a.set_xlabel("Resumed runs contribute their increments. V10 and V11 add no training.")
save(f,8,t)
d=pd.read_csv(TABLES/"v11-cohorts.csv")
p=d[d.cost==1].set_index("cohort")
q=pd.read_csv(TABLES/"per-seed-cost-financials.csv")
daily=pd.read_csv(DATA/"daily-portfolio-trajectories.csv",parse_dates=["trade_date"])
for c in ("equity","drawdown","weight_SPY","weight_QQQ","weight_TLT","weight_GLD","weight_USD"):daily[c]=pd.to_numeric(daily[c])
r=ROOT/"runs/etf_v8/development/results.json"
g=json.loads(r.read_text())["rows"]
dev=[]
for group,label in [("Control","PPO100k"),("SAC-discount","SAC100k"),("TQC-base-buffer100k","TQC100k"),("TD3-explore","TD3 screen")]:
    x=[a["scores"]["1"]["sharpe"] or 0 for a in g if a["name"]==group and a["budget"]==100352 and a["seed"] in (42,123,456)]
    dev.append({"algorithm":label,"sharpe":np.mean(x),"cells":len(x)})
pd.DataFrame(dev).to_csv(DATA/"algorithm-development.csv",index=False)
t="V8 algorithm comparison at 100,352 decisions"
f,a=ax(t,ylabel="Development Sharpe")
bars=a.bar([x["algorithm"] for x in dev],[x["sharpe"] for x in dev],color=[BLUE,ORANGE,GREEN,GRAY])
a.bar_label(bars,labels=[f"{x['sharpe']:.3f}\n{ x['cells']} cells" for x in dev],padding=3)
a.set_ylim(0,1.10)
save(f,9,t)
std=daily[daily.cost==1]
def series(label,field):
    return std[std.cohort==label].groupby("trade_date")[field].mean()
def datestyle(a):
    a.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
for i,t,field,y in [(10,"V11 portfolio equity","equity","USD"),(14,"V11 drawdown over time","drawdown","Drawdown (%)")]:
    f,a=ax(t,ylabel=y)
    for label,c in colors.items():
        s=series(label,field)
        a.plot(s.index,s*(-100 if i==14 else 1),label=label,color=c,lw=2)
    datestyle(a);a.legend(frameon=False,ncol=2)
    save(f,i,t)
for i,t,c,unit,mult in [(11,"V11 net return","net_return","Return (%)",100),(12,"V11 Sharpe","sharpe","Annualized Sharpe",1),(13,"V11 maximum drawdown","max_drawdown","Maximum drawdown (%)",100)]:
    f,a=ax(t,(10,5),unit)
    values=p[c].fillna(0)*mult
    bars=a.barh(values.index,values,color=[colors.get(n,GRAY) for n in values.index])
    a.invert_yaxis()
    a.bar_label(bars,fmt="%.3f" if mult==1 else "%.2f",padding=4)
    a.margins(x=.15)
    save(f,i,t)
t="V11 transaction-cost sensitivity"
f,a=ax(t,ylabel="Cohort mean net return (%)")
for n,c in colors.items():
    v=d[d.cohort==n].sort_values("cost")
    a.plot(v.cost,v.net_return*100,"o-",label=n,color=c,lw=2)
a.set_xticks([0,1,2],["Zero","Standard","Double"]);a.legend(frameon=False)
save(f,15,t)
t="TQC performance across three fixed seeds"
f,a=ax(t,ylabel="Net return (%)")
u=q[(q.cost==1)&(q.cohort=="TQC100")]
bars=a.bar(u.seed.astype(int).astype(str),u.net_return*100,color=GREEN)
a.bar_label(bars,labels=[f"{r.net_return:.2%}\nSharpe {r.sharpe:.3f}" for r in u.itertuples()],padding=4)
a.set_ylim(0,15);save(f,16,t)
t="TQC allocation history"
f,a=ax(t,ylabel="Mean marked portfolio weight (%)")
s=std[std.cohort=="TQC100"].groupby("trade_date")[[f"weight_{i}" for i in ("SPY","QQQ","TLT","GLD","USD")]].mean()
a.stackplot(s.index,s.T.to_numpy()*100,labels=["SPY","QQQ","TLT","GLD","Cash"],colors=[BLUE,GREEN,"#dca735","#a16997","#dce6ef"])
a.set_ylim(0,100);a.legend(frameon=False,ncol=5);datestyle(a);save(f,17,t)
t="TQC cash exposure"
f,a=ax(t,ylabel="Mean cash weight (%)")
a.plot(s.index,s.weight_USD*100,color=GREEN,lw=2);datestyle(a);save(f,18,t)
t="Executed ETF trades · TQC seed 42"
f,axs=plt.subplots(2,2,figsize=(11,6),layout="constrained")
f.suptitle(t,x=.015,ha="left",weight="bold")
tr=pd.read_csv(DATA/"executed-trades.csv",parse_dates=["date"])
b=std[(std.cohort=="TQC100")&(std.seed==42)]
for a,asset in zip(axs.flat,("SPY","QQQ","TLT","GLD")):
    a.plot(b.trade_date,b["close_"+asset],color=GRAY,lw=1.2,label="Adjusted close")
    for side,mark,c in [("Buy","^",GREEN),("Sell","v",ORANGE)]:
        z=tr[(tr.cohort=="TQC100")&(tr.seed==42)&(tr.cost==1)&(tr.symbol==asset)&(tr.side==side)]
        a.scatter(z.date,z.price,s=20,marker=mark,color=c,label=side,zorder=3)
    a.set_title(asset,loc="left");a.set_ylabel("Adjusted USD");datestyle(a)
axs.flat[0].legend(frameon=False,fontsize=8)
save(f,19,t)
t="Hold requests and realized settlement"
f,a=ax(t,ylabel="Sessions (%)")
x=np.arange(3);labels=list(colors)[:3]
for j,(c,l) in enumerate([("exact_hold_fraction","Policy Hold"),("no_fill_fraction","No fill"),("positive_intensity_no_fill_fraction","Positive request without fill")]):
    a.bar(x+(j-1)*.23,p.loc[labels,c]*100,.22,label=l,color=[BLUE,GREEN,ORANGE][j])
a.set_xticks(x,labels);a.legend(frameon=False)
save(f,20,t)
t="V11 reconciled financial attribution"
f,a=ax(t,ylabel="Mean P/L contribution (USD)")
assets=["SPY","QQQ","TLT","GLD","cash","fees","slippage"]
for j,n in enumerate(labels):
    z=q[(q.cost==1)&(q.cohort==n)]
    a.bar(np.arange(len(assets))+(j-1)*.25,[z["attribution_"+k].mean() for k in assets],.23,color=colors[n],label=n)
a.set_xticks(range(len(assets)),assets);a.legend(frameon=False)
save(f,21,t)
t="TQC allocation timing diagnostics"
f,a=ax(t,(10,5),ylabel="Mean annualized Sharpe")
z=pd.read_csv(TABLES/"timing-comparisons.csv");z=z[z.cohort=="TQC100"].groupby("diagnostic").sharpe.mean()
z=pd.concat((pd.Series({"Policy":p.loc["TQC100","sharpe"]}),z))
a.barh(z.index,z,color=[GREEN]+[GRAY]*(len(z)-1));a.invert_yaxis()
save(f,22,t)
t="Paired 95% block-bootstrap intervals"
f,a=ax(t,(9,3.4),"Comparator")
z=pd.read_csv(TABLES/"paired-bootstrap-intervals.csv")
z=z[(z.cohort=="TQC100")&(z.cost==1)&(z.metric=="annualized_sharpe")&z.reference.isin(["PPO250","SPY buy and hold"])]
for j,r in enumerate(z.itertuples()):
    point=p.loc["TQC100","sharpe"]-p.loc[r.reference,"sharpe"]
    a.errorbar(point,j,xerr=[[point-r.lower],[r.upper-point]],fmt="o",capsize=6,color=GREEN,lw=2)
a.axvline(0,color=GRAY,ls="--");a.set_yticks(range(len(z)),z.reference)
a.set_xlabel("TQC minus comparator annualized Sharpe")
save(f,23,t)
t="V11 risk and return at standard costs"
f,a=ax(t,ylabel="Net return (%)")
for n,r in p.iterrows():
    a.scatter(r.volatility*100,r.net_return*100,color=colors.get(n,GRAY),s=45)
    if n in colors or n in ("Cash","Monthly 60-40","Monthly momentum"):
        a.annotate(n,(r.volatility*100,r.net_return*100),xytext=(5,3),textcoords="offset points",fontsize=8)
a.set_xlabel("Annualized volatility (%)");a.margins(x=.19)
save(f,24,t)
t="Final application screenshot collection"
f,axs=plt.subplots(3,3,figsize=(15,10),layout="constrained")
f.suptitle(t,x=.02,ha="left",weight="bold")
for a in axs.flat:a.axis("off")
for a,shot in zip(axs.flat,shots):
    a.imshow(plt.imread(shot),aspect="equal")
    a.set_title(shot.stem[3:].replace("-"," "),loc="left",fontsize=10)
save(f,25,t)
for shot in shots:
    (OUT/"screenshots").mkdir(exist_ok=True)
    copyfile(shot,OUT/"screenshots"/shot.name)
def source(path):
    local=HERE/path
    return local if local.exists() else ROOT/path
for item in catalog:item["sources"]=[{"path":x,"sha256":sha(source(x))} for x in item["sources"]]
dump(HERE/"figure-inventory.json",sorted(catalog,key=lambda x:x["number"]))
print("Figures:",len(catalog))

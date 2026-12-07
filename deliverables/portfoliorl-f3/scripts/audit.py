"""Audit registered ETF workload and export verified archive-derived inputs."""
import csv
import gzip
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
DATA = HERE/"source-data"
TABLES = HERE/"tables"
R = ROOT/"runs"


def read(path):
    return json.loads(path.read_text())


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def csvout(path,rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def directory(v):
    return R/f"etf_v{v}"/"development"


def early_updates(path):
    with ZipFile(path) as archive:
        m=json.loads(archive.read("data"))
    return m["num_timesteps"],m["_n_updates"]*(m["n_steps"]//m["batch_size"])


def workload():
    records=[]
    financial={}
    audit_sources=set()
    def add(v, root, rows, *, early=False, base=None, min_budget=0):
        maxima={}
        for row in rows:
            if row.get("source"):
                continue
            name=row.get("name",row.get("config"))
            fold=row.get("fold","2019-21")
            seed=row["seed"]
            b=row["budget"]
            if b<=min_budget:
                continue
            ident=(name,seed,fold)
            if ident not in maxima or maxima[ident]["budget"]<b:
                maxima[ident]=row
            if early:
                label=root/row["label"]
                for c in range(3):
                    pattern=f"-{c}" if v==1 else f"-cost{c}"
                    financial[Path(str(label)+pattern+".json.gz").resolve()]=(v,"strategy")
            else:
                folder=root/"runs"/name/f"seed{seed}-{fold}"
                for c in range(3):
                    financial[(folder/f"{b}-cost{c}.json.gz").resolve()]=(v,"strategy")
        for ident,row in maxima.items():
            name,seed,fold=ident
            if early:
                source=root/(row["label"]+".zip")
                step,updates=early_updates(source)
                assert step==row["decisions"]
            else:
                source=root/"runs"/name/f"seed{seed}-{fold}"/f"{row['budget']}.zip"
                step,updates=row["budget"],row["training"]["gradient_updates"]
                assert source.exists()
            old_step,old_updates=(base[ident] if base else (0,0))
            records.append({"version":v,"configuration":name,"seed":seed,"fold":fold,
                "checkpoint":str(source.relative_to(ROOT)),"new_trajectory":int(base is None),
                "starting_decisions":old_step,"ending_decisions":step,"incremental_decisions":step-old_step,
                "starting_optimizer_steps":old_updates,"ending_optimizer_steps":updates,
                "incremental_optimizer_steps":updates-old_updates})
    def registered(file,key=None):
        audit_sources.add(file)
        d=read(file)
        return d[key] if key else d
    v1=R/"etf/development"
    for ver,root in ((1,v1),(2,directory(2)),(3,directory(3))):
        add(ver,root,registered(root/"results.json","runs"),early=True)
    v4=directory(4)
    add(4,v4,registered(v4/"stage-a.json")+registered(v4/"screening.json"))
    v5=directory(5)
    a=registered(v5/"track-a/results.json","checkpoints")
    base={(r["name"],r["seed"],r["fold"]):(r["budget"],r["training"]["gradient_updates"]) for r in a["250880"]}
    add(5,v5/"track-a",a["375296"],base=base)
    add(5,v5/"track-b",registered(v5/"track-b/results.json"))
    for v in range(6,10):
        root=directory(v)
        items=registered(root/"results.json","rows")
        if v==6:
            items+=registered(root/"parameter-matches.json","rows")
        add(v,root,items)
    # Final V1, V10 and V11 are distinct archived panels. Earlier development
    # benchmarks are counted once at their source, not on each downstream reuse.
    for path in (R/"etf/final").glob("*.json.gz"):
        financial[path.resolve()]=(1,"strategy" if path.name.startswith("B-") else "benchmark")
    for path in v1.glob("*.json.gz"):
        if path.resolve() not in financial and path.name.rsplit("-",1)[0] in registered(v1/"results.json","benchmarks"):
            financial[path.resolve()]=(1,"benchmark")
    for path in directory(2).glob("*-benchmark-*.json.gz"):
        financial[path.resolve()]=(2,"benchmark")
    for path in (directory(9)/"predictive-replays").glob("*.json.gz"):
        financial[path.resolve()]=(9,"benchmark")
    for path in (directory(10)/"replays").rglob("*.json.gz"):
        financial[path.resolve()]=(10,"ensemble")
    evaluation=R/"etf_v11/independent"
    for r in registered(evaluation/"financial-results.json","results"):
        financial[(evaluation/r["replay"]).resolve()]=(11,"strategy" if r["seed"] is not None else "benchmark")
    scans=[]
    for file,(v,kind) in sorted(financial.items()):
        with gzip.open(file,"rt") as stream:
            n=len(json.load(stream)["replay"])
        scans.append({"version":v,"class":kind,"archive":str(file.relative_to(ROOT)),"evaluation_decisions":n})
    csvout(DATA/"training-ledger.csv",records)
    csvout(DATA/"evaluation-ledger.csv",scans)
    cumulative=0
    counts=[]
    for v in range(1,12):
        t=[r for r in records if r["version"]==v]
        e=[r for r in scans if r["version"]==v]
        steps=sum(r["incremental_decisions"] for r in t)
        cumulative+=steps
        counts.append({"version":v,"new_trajectories":sum(r["new_trajectory"] for r in t),
            "continued_from_prior_phase":sum(not r["new_trajectory"] for r in t),"training_decisions":steps,
            "optimizer_steps":sum(r["incremental_optimizer_steps"] for r in t),"cumulative_decisions":cumulative,
            "evaluation_replays":len(e),"evaluation_decisions":sum(r["evaluation_decisions"] for r in e)})
    csvout(TABLES/"research-workload.csv",counts)
    dump(DATA/"training-source-index.json",sorted(str(x.relative_to(ROOT)) for x in audit_sources))
    return counts


def final_panel():
    base=R/"etf_v11/independent"
    protocol=read(base/"frozen-protocol.json")
    assert sha(base/"frozen-protocol.json")=="e103fe97ce90be412e2ed82b35e94f463a898b868e4d95b85cc74b230e60e052"
    marker=read(base/"consumption.json")
    assert marker["completed"] and marker["financial_results_sha256"]==sha(base/"financial-results.json")
    records=read(base/"financial-results.json")["results"]
    groups=defaultdict(list)
    for r in records:
        file=base/r["replay"]
        assert sha(file)==r["sha256"]
        with gzip.open(file,"rt") as stream:
            payload=json.load(stream)
        assert payload["metrics"]==r["metrics"] and len(payload["replay"])==229
        groups[r["cohort"],r["cost"]].append(r["metrics"])
    keys=["ending_equity","net_return","cagr","sharpe","sortino","max_drawdown","calmar","volatility","costs","turnover","rebalances","exact_hold_fraction","no_fill_fraction","positive_intensity_no_fill_fraction","longest_hold","mean_sessions_between","consecutive_rebalance_fraction"]
    def mean_defined(vals):
        vals=[x for x in vals if x is not None]
        return sum(vals)/len(vals) if vals else None
    panel=[]
    for (name,cost),rows in groups.items():
        panel.append({"cohort":name,"cost":cost,"runs":len(rows),**{k:mean_defined([r[k] for r in rows]) for k in keys}})
    csvout(TABLES/"v11-cohorts.csv",panel)
    for name in ("per-seed-cost-financials.csv","daily-portfolio-trajectories.csv","executed-trades.csv",
                 "chronological-block-results.csv","timing-comparisons.csv","paired-bootstrap-intervals.csv"):
        target=TABLES if name!="daily-portfolio-trajectories.csv" and name!="executed-trades.csv" else DATA
        (target/name).write_bytes((base/name).read_bytes())
    return protocol,records,panel


if __name__=="__main__":
    counts=workload()
    final_panel()
    print(counts)

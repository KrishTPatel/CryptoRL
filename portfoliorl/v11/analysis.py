"""Locked V11 inference analysis, paired uncertainty and timing diagnostics."""
from collections import defaultdict
import gzip
import json
from statistics import mean
from time import perf_counter

import numpy as np

from cryptorl.etf.data import UNIVERSE,digest,write
from cryptorl.etf.evaluate import metrics
from portfoliorl.v3.report import csv_write
from portfoliorl.v4.financial import matched
from portfoliorl.v5.timing import periodic_matched,prescribed,risk_matched
from portfoliorl.v11.protocol import OUTPUT,locked
from portfoliorl.v10.inventory import read


def open_replay(output,entry):
    path = output/entry["replay"]
    if digest(path)!=entry["sha256"]:
        raise ValueError("Replay artifact digest changed")
    with gzip.open(path,"rt") as stream:
        payload = json.load(stream)
    if payload["metrics"]!=entry["metrics"]:
        raise ValueError("Replay metrics differ from saved summary")
    return payload["replay"]


def daily(trace):
    return np.asarray([r["equity"]/r["previous_equity"]-1 for r in trace])


def sharpe(returns,axis=-1):
    avg = np.mean(returns,axis=axis)
    std = np.std(returns,axis=axis)
    return np.divide(np.sqrt(252)*avg,std,out=np.zeros_like(avg),where=std>0)


def circular_indices(n,length,count,seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(n,size=(count,(n+length-1)//length))
    return ((starts[:,:,None]+np.arange(length))%n).reshape(count,-1)[:,:n]


def bootstrap(left,right,indices,confidence):
    array = lambda x:np.atleast_2d(x)
    left,right = array(left),array(right)
    if left.shape[1]!=right.shape[1]:
        raise ValueError("Unaligned return bootstrap")
    samples_a,samples_b = (x[:,indices] for x in (left,right))
    alpha = (1-confidence)/2
    result = {}
    for key,diff in (
        ("annualized_sharpe",sharpe(samples_a).mean(axis=0)-sharpe(samples_b).mean(axis=0)),
        ("net_return",np.prod(1+samples_a,axis=-1).mean(axis=0)-np.prod(1+samples_b,axis=-1).mean(axis=0)),
        ("mean_daily_return",samples_a.mean(axis=(0,2))-samples_b.mean(axis=(0,2))),
    ):
        result[key] = np.quantile(diff,[alpha,1-alpha]).tolist()
    return result


def block_rows(entries,traces,protocol):
    out = []
    lengths = protocol["success"]["chronological_blocks"]
    for row in entries:
        trace = traces[row["cohort"],row["seed"],row["cost"]]
        start = 0
        for n,length in enumerate(lengths,1):
            block = trace[start:start+length]
            first = block[0]["previous_equity"]
            end = block[-1]["equity"]
            equity = np.r_[first,[r["equity"] for r in block]]
            drawdown = 1-equity/np.maximum.accumulate(equity)
            out.append({"cohort":row["cohort"],"seed":row["seed"],"cost":row["cost"],"block":n,
                        "first":block[0]["date"],"last":block[-1]["date"],"sessions":length,
                        "sharpe":float(sharpe(daily(block))),"net_return":float(end/first-1),
                        "drawdown":float(drawdown.max())})
            start += length
    return out


def gates(candidates,reference,blocks,momentum,benchmark,protocol):
    P = protocol["success"]["challenger_gates"]
    rname = reference[0]["cohort"]
    name = candidates[0]["cohort"]
    groups = defaultdict(list)
    for item in candidates+(reference if name!=rname else []):
        groups[item["cohort"],item["cost"]].append(item)
    ca = lambda key,cost=1:mean(r["metrics"][key] or 0. for r in groups[name,cost])
    rf = lambda key,cost=1:mean(r["metrics"][key] or 0. for r in groups[rname,cost])
    if name==rname:
        return {"positive_seed_count":sum(r["metrics"]["net_return"]>0 for r in groups[name,1])>=2,
                "benchmark_cagr":ca("cagr")>=benchmark[1]["cagr"],
                "benchmark_standard_sharpe":ca("sharpe")>=(benchmark[1]["sharpe"] or 0.),
                "benchmark_double_sharpe":ca("sharpe",2)>=(benchmark[2]["sharpe"] or 0.)}
    by_block = {(n,k):mean(r["sharpe"] for r in blocks if r["cohort"]==n and r["block"]==k and r["cost"]==1)
                for n in (name,rname) for k in (1,2,3)}
    foldwins = sum(by_block[name,k]>by_block[rname,k] for k in (1,2,3))
    seeds = {r["seed"]:r["metrics"]["sharpe"] or 0. for r in groups[rname,1]}
    seedwins = sum((r["metrics"]["sharpe"] or 0.)>seeds[r["seed"]] for r in groups[name,1])
    return {"sharpe_gain":ca("sharpe")-rf("sharpe")>=P["min_sharpe_gain"],
            "cagr":ca("cagr")-rf("cagr")>=P["min_standard_cagr_gain"],
            "fold_consistency":foldwins>=P["min_positive_fold_and_seed_averages"],
            "seed_consistency":seedwins>=P["min_positive_fold_and_seed_averages"],
            "momentum_sharpe":ca("sharpe")>=(momentum["sharpe"] or 0.)-P["momentum_max_sharpe_shortfall"],
            "momentum_cagr":ca("cagr")>=momentum["cagr"]-P["momentum_max_cagr_shortfall"],
            "drawdown":max(r["metrics"]["max_drawdown"] for r in groups[name,1])<=P["max_drawdown"] and
                       ca("max_drawdown")-rf("max_drawdown")<=P["max_mean_drawdown_excess"],
            "double_cost":ca("sharpe",2)-rf("sharpe",2)>=P["min_double_cost_sharpe_gain"],
            "no_cash_collapse":all(r["metrics"]["allocation"]["USD"]<.995 for r in groups[name,1])}


def fixed_timing(env,trace,original,rule):
    orders = [(r["target"],r["intensity"]) for r in trace]
    confirmed = prescribed(env,orders)
    np.testing.assert_allclose([r["equity"] for r in trace],[r["equity"] for r in confirmed],rtol=0,atol=1e-8)
    output = {"static exposure":matched(env,trace),"monthly exposure":periodic_matched(env,original),
              "static risk matched":risk_matched(env,original)}
    for lag in rule["delays"]:
        delayed = [([0.]*4+[1.],0.)]*lag+orders[:-lag]
        output[f"delay {lag}"] = {"metrics":metrics(prescribed(env,delayed),UNIVERSE)}
    for seed in rule["shuffle_seeds"]:
        order = np.random.default_rng(seed).permutation(len(orders))
        output[f"shuffle {seed}"] = {"metrics":metrics(prescribed(env,[orders[i] for i in order]),UNIVERSE)}
    return output


def settlement_environment(trace,normalizer):
    """Build a settlement-only environment from the recorded execution marks."""
    import pandas as pd
    from cryptorl.etf.data import DEFAULT,load
    from cryptorl.etf.env import PortfolioEnv
    class SettlementEnv(PortfolioEnv):
        def observation(self):
            return None
    warm = load(DEFAULT,"test",frozen=True).tail(320)
    env = SettlementEnv(warm,normalizer,cost=1)
    env.start = len(warm)-1
    env.dates = warm.index.append(pd.DatetimeIndex([r["date"] for r in trace]))
    env.opens = np.concatenate((env.opens,np.asarray([r["open"] for r in trace])))
    env.closes = np.concatenate((env.closes,np.asarray([r["close"] for r in trace])))
    if not np.array_equal(env.closes[env.start],trace[0]["previous_close"]):
        raise ValueError("Recorded and pre-reserve diagnostic seam differ")
    return env


def run(output=OUTPUT):
    start = perf_counter()
    protocol,sha = locked(output)
    frozen = read(output/"financial-results.json")
    if frozen["protocol_sha256"]!=sha or not read(output/"consumption.json")["completed"]:
        raise ValueError("No completed locked ETF panel")
    entries = frozen["results"]
    traces = {(r["cohort"],r["seed"],r["cost"]):open_replay(output,r) for r in entries}
    audit = read(output/"price-integrity-audit.json")
    if any([r["date"] for r in trace]!=audit["eligible_dates"] for trace in traces.values()):
        raise ValueError("An archived replay does not cover the exact registered dates")
    ref = protocol["success"]["primary_reference"]
    names = list(dict.fromkeys(r["cohort"] for r in protocol["panel"]))
    reference = [r for r in entries if r["cohort"]==ref]
    benchmark = protocol["success"]["reference_benchmark"]
    bmetrics = {r["cost"]:r["metrics"] for r in entries if r["cohort"]==benchmark}
    momentum = next(r["metrics"] for r in entries if r["cohort"]=="Monthly momentum" and r["cost"]==1)
    blocks = block_rows(entries,traces,protocol)
    csv_write(output/"chronological-block-results.csv",blocks)
    check = {}
    for name in names:
        group = [r for r in entries if r["cohort"]==name]
        flags = gates(group,reference,blocks,momentum,bmetrics,protocol)
        standard = [r["metrics"]["net_return"] for r in group if r["cost"]==1]
        category = "meets" if all(flags.values()) else (
            "partial" if mean(standard)>0 and sum(r>0 for r in standard)>=2 else "fails")
        check[name] = {"classification":category,"checks":flags}
    boot = protocol["uncertainty"]
    indices = circular_indices(len(audit["eligible_dates"]),boot["block_length"],boot["replicates"],boot["rng_seed"])
    ci = []
    for cost in (1,2):
        for name in names:
            left = [daily(traces[name,s,cost]) for s in protocol["seeds"]]
            for peer in (ref,benchmark,"Monthly momentum","SPY buy and hold","QQQ buy and hold"):
                if name==peer:
                    continue
                peer_seeds = protocol["seeds"] if peer in names else [None]
                right = [daily(traces[peer,s,cost]) for s in peer_seeds]
                gaps = bootstrap(left,right,indices,boot["confidence"])
                ci.append({"cohort":name,"reference":peer,"cost":cost,**gaps})
    write(output/"paired-bootstrap.json",ci)
    timing = []
    for item in protocol["panel"]:
        name,seed = item["cohort"],item["seed"]
        trace = traces[name,seed,1]
        original = next(r["metrics"] for r in entries if r["cohort"]==name and r["seed"]==seed and r["cost"]==1)
        env = settlement_environment(trace,item["normalizer"])
        diagnostics = fixed_timing(env,trace,original,protocol["timing_diagnostics"])
        timing.append({"cohort":name,"seed":seed,"original":original,"comparators":diagnostics})
    write(output/"timing-diagnostics.json",timing)
    write(output/"success-criteria.json",check)
    write(output/"analysis-runtime.json",{"wall_seconds":perf_counter()-start})
    print("Completed locked uncertainty, timing and success analyses",flush=True)


if __name__=="__main__":
    run()

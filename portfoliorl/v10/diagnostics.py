"""Shared-state diversity and retrospective timing audits."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
from itertools import combinations
from time import perf_counter,process_time

import numpy as np

from cryptorl.etf.data import write
from cryptorl.etf.evaluate import metrics
from portfoliorl.v2.run import make_env
from portfoliorl.v4.financial import matched
from portfoliorl.v5.timing import DELAYS,SHUFFLES,periodic_matched,prescribed,risk_matched
from portfoliorl.v10.inventory import archived,context,read
from portfoliorl.v10.study import OUTPUT,avg


def load(output,name,fold,cohort="full",cost=1):
    path = output/"replays"/name/f"{fold}-{cohort}-cost{cost}.json.gz"
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


@lru_cache(maxsize=48)
def independent_returns(family,seed,fold):
    replay = archived(family,seed,fold,1)
    values = np.r_[replay["metrics"]["starting_equity"],[x["equity"] for x in replay["replay"]]]
    return values[1:]/values[:-1]-1


def correlation(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None


def diversity(trace,fold):
    keys = trace[0]["member_keys"]
    i = np.asarray([r["member_intensity"] for r in trace])
    d = np.asarray([r["member_desired"] for r in trace])-np.asarray([r["decision_weights"] for r in trace])[:,None,:]
    targets = np.asarray([r["member_desired"] for r in trace])
    ensemble = np.asarray([r["ensemble_decision_desired"] for r in trace])
    held = i==0
    actual_hold = np.asarray([r["intensity"]==0 for r in trace])
    fills = np.asarray([bool(r["trades"]) for r in trace])
    pairs = []
    individual = []
    historical = []
    for key in keys:
        family,seed = key.split(":")
        historical.append(independent_returns(family,int(seed),fold))
    for j,key in enumerate(keys):
        individual.append({"member":key,"shared_state_hold":float(held[:,j].mean()),
                           "mean_intensity":float(i[:,j].mean()),
                           "mean_desired_allocation":targets[:,j].mean(axis=0).tolist(),
                           "mean_l1_from_ensemble":float(np.abs(targets[:,j]-ensemble).sum(axis=1).mean())})
    for a,b in combinations(range(len(keys)),2):
        left,right = d[:,a],d[:,b]
        mask = (np.abs(left)>1e-9)&(np.abs(right)>1e-9)
        pairs.append({"a":keys[a],"b":keys[b],"independent_return_correlation":correlation(historical[a],historical[b]),
                      "shared_requested_delta_correlation":correlation(left.ravel(),right.ravel()),
                      "member_hold_agreement":float((held[:,a]==held[:,b]).mean()),
                      "active_direction_agreement":float((np.sign(left[mask])==np.sign(right[mask])).mean()) if mask.any() else None})
    return {"members":individual,"pairs":pairs,"all_member_hold":float(held.all(axis=1).mean()),
            "member_hold_average":float(held.mean()),"ensemble_hold":float(actual_hold.mean()),
            "nonunanimous_exact_hold":float((actual_hold&~held.all(axis=1)).mean()),
            "non_hold_no_fill":float((~actual_hold&~fills).mean()),
            "delta_dispersion":float(d.std(axis=1).mean()),"intensity_dispersion":float(i.std(axis=1).mean()),
            "mean_family_weights":np.asarray([r["family_weights"] for r in trace]).mean(axis=0).tolist(),
            "mean_agreement":float(np.mean([r["consensus"] for r in trace]))}


def analyze(task):
    output,name,fold,do_timing = task
    start = process_time()
    data = load(output,name,fold)
    steps = data["replay"]
    split,spec = context(fold)
    env = make_env(split,"Control",spec)
    orders = [(r["target"],r["intensity"]) for r in steps]
    check = prescribed(env,orders)
    np.testing.assert_allclose([r["equity"] for r in check],[r["equity"] for r in steps],rtol=0,atol=1e-8)
    stats = {"static exposure":matched(env,steps),"monthly exposure":periodic_matched(env,data["metrics"]),
             "static risk matched":risk_matched(env,data["metrics"])}
    if do_timing:
        for lag in DELAYS:
            delayed = [([0.]*4+[1.],0.)]*lag+orders[:-lag]
            stats[f"delay {lag}"] = {"metrics":metrics(prescribed(env,delayed),env.symbols)}
        for seed in SHUFFLES:
            permutation = np.random.default_rng(seed).permutation(len(orders))
            stats[f"shuffle {seed}"] = {"metrics":metrics(prescribed(env,[orders[i] for i in permutation]),env.symbols)}
    return {"name":name,"fold":fold,"comparators":stats,"diversity":diversity(steps,fold),
            "original":data["metrics"],"cpu_seconds":process_time()-start}


def run(output=OUTPUT,workers=6):
    start = perf_counter()
    selections = read(output/"selection.json")
    study = read(output/"results.json")
    strongest_all = max(selections["ranked"],key=lambda n:avg([r for r in study["rows"] if r["name"]==n and r["cohort"]=="full"]))
    names = set(selections["options"])
    timing = {*selections["diagnostic"],strongest_all}
    tasks = [(output,r["name"],r["fold"],r["name"] in timing) for r in study["rows"]
             if r["cohort"]=="full" and r["name"] in names]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(analyze,tasks))
    write(output/"diagnostics.json",{"rows":rows,"strongest_all_fold":strongest_all,
               "wall_seconds":perf_counter()-start,"cpu_seconds":sum(r["cpu_seconds"] for r in rows)})
    print("Verified consolidated timing and diversity for",len(rows),"ensemble fold replays",flush=True)


if __name__=="__main__":
    run()

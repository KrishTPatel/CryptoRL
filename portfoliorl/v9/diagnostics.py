"""Locked predictive benchmarks, interventions, and causal timing replays."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from time import perf_counter,process_time

import numpy as np
import torch

from cryptorl.etf.data import write
from cryptorl.etf.evaluate import metrics
from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import build,make_env
from portfoliorl.v4.financial import matched
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import MeasuredPPO
from portfoliorl.v5.timing import DELAYS,SHUFFLES,periodic_matched,prescribed,risk_matched,rows_from
from portfoliorl.v8.study import OUTPUT as V8
from portfoliorl.v8.training import ALGORITHMS
from portfoliorl.v9.hybrid import Profile,cache,make,matrix,read
from portfoliorl.v9.prediction import TARGETS,dataset,interval,loss,score
from portfoliorl.v9.study import MID,OUTPUT
from portfoliorl.v9.training import LONG,fold_map,score_replay


def archived(output,row,cost=1):
    source = {"v4":V4,"v8":V8}.get(row.get("source"),output)
    file_row = dict(row,name=row.get("disk_name",row["name"]))
    return rows_from(source,file_row,cost)


def predictive_rules(output):
    out = {}
    folder = output/"predictive-replays"
    folder.mkdir(exist_ok=True)
    skill = {}
    for fold_id,fold in fold_map().items():
        prepared = build(fold,"Control")
        cached = cache(output,fold_id)
        expected = fold.evaluation.strftime("%Y-%m-%d").tolist()
        out[fold_id] = {}
        data = dataset(fold.history)
        skill[fold_id] = {}
        for target in (set(cached)&set(TARGETS)):
            _,h = TARGETS[target]
            decision = np.arange(len(fold.train)-1,len(fold.history)-h)
            y,p = data.targets[target][decision],cached[target][decision]
            b = cached[f"baseline__{target}"][decision]
            delta = loss(target,y,b)-loss(target,y,p)
            skill[fold_id][target] = {"predictor":score(target,y,p),"baseline":score(target,y,b),
                                     "gain":float(delta.mean()),"gain_interval_90":interval(delta,h),
                                     "first":str(fold.history.index[decision[0]].date()),
                                     "last":str(fold.history.index[decision[-1]].date())}
        if "loss20" not in cached:
            continue
        for use_base in (False,True):
            signal = cached["baseline__loss20" if use_base else "loss20"]
            for rule in ("Rank","Inverse"):
                name = ("Frequency" if use_base else "Predictive")+rule
                out[fold_id][name] = {}
                for cost in (0,1,2):
                    env = make_env(fold,"Control",prepared,cost=cost)
                    env.reset()
                    orders = []
                    for j,i in enumerate(range(env.i,env.last)):
                        p = signal[i]
                        selected = np.argsort(p,kind="stable")[:2]
                        if rule=="Rank":
                            target = np.zeros(4)
                            target[selected] = .5
                        else:
                            target = 1/(.05+p)
                            target /= target.sum()
                        defensive = .25 if p[selected].mean()>.2 else 0.
                        target = np.r_[(1-defensive)*target,defensive]
                        rebalance = j==0 or env.dates[i].month!=env.dates[i+1].month
                        orders.append((target,float(rebalance)))
                    trace = prescribed(env,orders)
                    if [r["date"] for r in trace]!=expected:
                        raise ValueError("Predictive benchmark dates changed")
                    m = metrics(trace,env.symbols)
                    m.update(concentration=float(np.square([r["weights"] for r in trace]).sum(axis=1).mean()),
                             zero_intensity_fraction=m["zero_intensity"]/len(trace),
                             intensity_quantiles=np.quantile([r["intensity"] for r in trace],[.1,.5,.9]).tolist())
                    out[fold_id][name][str(cost)] = m
                    with gzip.open(folder/f"{fold_id}-{name}-cost{cost}.json.gz","wt") as stream:
                        json.dump({"metrics":m,"replay":trace},stream,allow_nan=False)
    write(output/"predictive-benchmarks.json",out)
    write(output/"outer-predictor-skill.json",skill)


def diagnose(task):
    output,row,profile,neutral,full = task
    cpu = process_time()
    torch.set_num_threads(1)
    fold = fold_map()[row["fold"]]
    prepared = build(fold,"Control")
    archived_folder,data = archived(output,row)
    model = (MeasuredPPO if row["algorithm"]=="PPO" else ALGORITHMS["TQC"]).load(
        archived_folder/f"{row['budget']}.zip",device="cpu")
    cached = cache(output,row["fold"])
    values = matrix(cached,profile,"neutral" if neutral else "live") if profile else np.zeros((len(fold.history),0),dtype=np.float32)
    env = make(fold,prepared,values)
    steps = data["replay"]
    original = [(step["target"],step["intensity"]) for step in steps]
    verified = score_replay(env,model)
    np.testing.assert_allclose([r["equity"] for r in verified["replay"]],[r["equity"] for r in steps],rtol=0,atol=1e-7)
    in_sample = score_replay(make(fold,prepared,values,in_sample=True),model)["metrics"]
    result = {key:row[key] for key in ("name","fold","seed","budget")}
    result.update(original=verified["metrics"],in_sample=in_sample)
    if profile and not neutral:
        prefix = len(fold.train)-1
        ablation = {"neutral":np.zeros_like(values),"historical baseline":matrix(cached,profile,"baseline")}
        for lag in DELAYS:
            ablation[f"forecast delay {lag}"] = values[np.maximum(0,np.arange(len(values))-lag)]
        for seed in SHUFFLES:
            perm = np.arange(len(values))
            perm[prefix:-1] = np.random.default_rng(seed).permutation(perm[prefix:-1])
            ablation[f"forecast shuffle {seed}"] = values[perm]
        for j,(target,representation) in enumerate(profile.components):
            if len(profile.components)>1:
                masked = list(profile.components)
                left = sum(1 if r=="market" else 4 for _,r in masked[:j])
                right = left+(1 if representation=="market" else 4)
                changed = values.copy()
                changed[:,left:right] = 0.
                ablation[f"remove {target} {representation}"] = changed
        result["forecast_ablations"] = {}
        for name,changed in ablation.items():
            alt = score_replay(make(fold,prepared,changed),model)
            action1,action2 = (np.asarray([r["action"] for r in trace]) for trace in (steps,alt["replay"]))
            result["forecast_ablations"][name] = {"metrics":alt["metrics"],
                "mean_abs_action_change":float(np.abs(action1-action2).mean()),
                "hold_flip":float(((action1[:,-1]<=0)!=(action2[:,-1]<=0)).mean())}
        if "loss20" in cached:
            data_y = dataset(fold.history).targets["loss20"][prefix:prefix+len(steps)]
            data_p = cached["loss20"][prefix:prefix+len(steps)]
            eligible = np.isfinite(data_y).all(axis=1)
            trades = np.array([bool(row["trades"]) for row in steps])
            allocation = np.asarray([row["weights"] for row in steps])[:,:4]
            deltas = np.abs(np.diff(data_p,axis=0,prepend=data_p[:1])).mean(axis=1)
            result["decision_condition"] = {}
            for name,mask in (("fill",trades),("no fill",~trades)):
                part = mask&eligible
                if part.any():
                    result["decision_condition"][name] = {"sessions":int(part.sum()),
                        "brier":float(np.mean((data_y[part]-data_p[part])**2)),
                        "predicted_loss":float(data_p[part].mean()),"observed_loss":float(data_y[part].mean()),
                        "cross_asset_change":float(deltas[part].mean()),
                        "exposure_weighted_predicted_loss":float((allocation[part]*data_p[part]).sum(axis=1).mean())}
    if full:
        result["timing"] = {"static exposure":matched(env,steps),"monthly exposure":periodic_matched(env,data["metrics"]),
                            "static risk matched":risk_matched(env,data["metrics"])}
        for lag in DELAYS:
            schedule = [([0.]*4+[1.],0.)]*lag+original[:-lag]
            result["timing"][f"delay {lag}"] = {"metrics":metrics(prescribed(env,schedule),env.symbols)}
        for seed in SHUFFLES:
            order = np.random.default_rng(seed).permutation(len(original))
            result["timing"][f"shuffle {seed}"] = {"metrics":metrics(prescribed(env,[original[i] for i in order]),env.symbols)}
    result["cpu_seconds"] = process_time()-cpu
    return result


def run(output=OUTPUT,workers=6):
    clock = perf_counter()
    predictive_rules(output)
    rows = read(output/"results.json")["rows"]
    sel = read(output/"selection.json")
    profiles = {name:Profile(tuple(tuple(c) for c in spec["components"]),spec["family"]) for name,spec in sel["options"].items()}
    jobs = []
    for row in rows:
        name,seed,budget = (row[k] for k in ("name","seed","budget"))
        core = name in {"Control","TQC-Control",*sel["confirmed"],*sel["neutral_retrains"]}
        full = core and seed in SEEDS and budget in (MID,LONG) or name==sel["transfer"] and seed==42 and budget==MID
        if full or name in profiles and seed==42 and budget==MID:
            jobs.append((output,row,profiles.get(name),name.startswith("TQC-Zero-"),full))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(diagnose,jobs))
    write(output/"diagnostics.json",outcomes)
    write(output/"diagnostic-runtime.json",{"wall_seconds":perf_counter()-clock,
                                           "cpu_seconds":sum(r["cpu_seconds"] for r in outcomes)})
    print("Verified predictive-only portfolios and",len(outcomes),"diagnostic trajectories",flush=True)


if __name__=="__main__":
    run()

"""Hybrid TQC/PPO checkpoints with cached predictive inputs."""
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from cryptorl.etf.data import write
from cryptorl.etf.evaluate import replay
from portfoliorl.v2.protocol import ARCH
from portfoliorl.v2.run import build
from portfoliorl.v4.training import Capture,MeasuredPPO,Settings,resume
from portfoliorl.v7.environment import REGIMES,regimes
from portfoliorl.v8.training import ALGORITHMS,Configuration,checkpoint,critic_probe,fold_map,parameters,restore
from portfoliorl.v9.hybrid import cache,make,matrix,read

TQC_CONFIG = Configuration("TQC",buffer=100000)
BUDGETS = (25600,50176,74752,100352)
LONG = 250880


def score_replay(env,model=None,name=None):
    result = replay(env,model=model,name=name)
    rows = result["replay"]
    m = result["metrics"]
    m.update(concentration=float(np.square(np.asarray([r["weights"] for r in rows])).sum(axis=1).mean()),
             zero_intensity_fraction=m["zero_intensity"]/len(rows),
             actual_no_fill_fraction=1-m["rebalances"]/len(rows),
             intensity_quantiles=np.quantile([r["intensity"] for r in rows],[.1,.5,.9]).tolist(),
             consecutive_fill_fraction=float(np.mean([bool(a["trades"] and b["trades"]) for a,b in zip(rows,rows[1:])])),
             longest_hold=max((len(list(group)) for hold,group in __import__("itertools").groupby(
                 row["intensity"]==0 for row in rows) if hold),default=0))
    return result


def evaluation(fold,prepared,values,model,folder,budget):
    results = {}
    expected = fold.evaluation.strftime("%Y-%m-%d").tolist()
    for cost in (0,1,2):
        data = score_replay(make(fold,prepared,values,cost=cost),model)
        if [r["date"] for r in data["replay"]]!=expected:
            raise ValueError("Development replay dates changed")
        with gzip.open(folder/f"{budget}-cost{cost}.json.gz","wt",compresslevel=2) as stream:
            json.dump(data,stream,allow_nan=False,separators=(",",":"))
        results[str(cost)] = data["metrics"]
    return results


def fit(task):
    start,cpu = perf_counter(),process_time()
    root,name,profile,seed,fold_id,budgets,neutral = task
    root = Path(root)
    torch.set_num_threads(1)
    fold = fold_map()[fold_id]
    prepared = build(fold,"Control")
    store = cache(root,fold_id)
    np.testing.assert_array_equal(store["dates"],fold.history.index.strftime("%Y-%m-%d"))
    values = matrix(store,profile,"neutral" if neutral else "live")
    fit_env = make(fold,prepared,values,training=True)
    folder = root/"runs"/name/f"seed{seed}-{fold_id}"
    folder.mkdir(parents=True,exist_ok=True)
    identity = {"profile":asdict(profile),"neutral":neutral,"obs":fit_env.observation_space.shape[0],
                "cache_sha256":read(root/"prediction-manifest.json")["folds"][fold_id]["sha256"]}
    spec = folder/"settings.json"
    if spec.exists() and read(spec)!=json.loads(json.dumps(identity)):
        raise ValueError("Hybrid checkpoint inputs changed")
    if not spec.exists():
        write(spec,identity)
    prior = max((int(p.stem) for p in folder.glob("*.state") if (folder/f"financial-{p.stem}.json").exists()
                 and int(p.stem)<=max(budgets)),default=0)
    ppo = profile.family=="PPO"
    kind = MeasuredPPO if ppo else ALGORITHMS["TQC"]
    model = None
    results = []
    labels = {int(d.strftime("%Y%m%d")):REGIMES[label] for d,label in zip(fold.train.index,regimes(fold.train))}
    for budget in budgets:
        path = folder/f"financial-{budget}.json"
        if not path.exists():
            if model is None:
                if prior:
                    model = resume(folder/str(prior),fit_env) if ppo else restore("TQC",folder,prior,fit_env)
                else:
                    options = {"policy_kwargs":{"net_arch":ARCH},**Settings().options()} if ppo else TQC_CONFIG.options()
                    model = kind("MlpPolicy",fit_env,seed=seed,device="cpu",**options)
            already = model.num_timesteps
            if ppo:
                latest = read(folder/f"{already}.json")["session_visits"] if already else {}
                model.learn(budget-already,reset_num_timesteps=False,callback=Capture((budget,),folder,latest))
                count = sum(p.numel() for p in model.policy.parameters())
                stats,params = read(folder/f"{budget}.json"),{"total":count}
            else:
                model.learn(budget-already,reset_num_timesteps=False)
                buffer = model.replay_buffer
                t = int(model._n_updates)
                stats = {"decisions":budget,"gradient_updates":3*t,"critic_updates":t,"actor_updates":t,
                         "temperature_updates":t,"unique_training_sessions":len(buffer.visits),
                         "repeated_decisions":budget-len(buffer.visits),"session_visits":dict(buffer.visits),
                         "last_rollout":{k.removeprefix("train/"):float(v) for k,v in model.logger.name_to_value.items()
                                         if k.startswith("train/") and np.isscalar(v)},
                         "replay":buffer.audit(labels,max(labels)),"critic":critic_probe(model)}
                if budget==max(budgets):
                    checkpoint(model,folder,budget)
                else:
                    model.save(folder/f"{budget}.zip")
                params = parameters(model)
            if model.num_timesteps!=budget or any(not np.isfinite(x) for x in stats["last_rollout"].values()
                                                 if isinstance(x,(float,int))):
                raise ValueError("Incomplete budget or nonfinite optimizer statistics")
            scores = evaluation(fold,prepared,values,model,folder,budget)
            write(path,{"name":name,"algorithm":profile.family,"fold":fold_id,"seed":seed,"budget":budget,
                        "training":stats,"parameters":params,"observations":fit_env.observation_space.shape[0],"scores":scores})
            if not ppo and budget==max(budgets):
                for old in folder.glob("*.state"):
                    if old.stem!=str(budget):
                        old.unlink()
        results.append(read(path))
    return results,{"name":name,"seed":seed,"fold":fold_id,"budget":max(budgets),
                    "wall_seconds":perf_counter()-start,"cpu_seconds":process_time()-cpu}

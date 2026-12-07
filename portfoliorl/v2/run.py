"""Run the V2 observation ablation on registered development folds."""

import argparse
import fcntl
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from cryptorl.etf.data import frozen_feature_digest, DEFAULT, digest, write
from cryptorl.etf.evaluate import BENCHMARKS, replay
from cryptorl.paths import ROOT
from portfoliorl.v2.features import GROUPS, WARMUP, ObservationEnv, fit_market, market
from portfoliorl.v2.protocol import ARCH, CHECKPOINTS, EPISODE, PPO_OPTIONS, PROMOTION, REWARD, SEEDS, folds

OUTPUT = ROOT/"runs/etf_v2/development"


class Telemetry(BaseCallback):
    def __init__(self):
        super().__init__()
        self.output = []

    def optimizer(self):
        return {k.removeprefix("train/"):float(v) for k,v in self.model.logger.name_to_value.items()
                if k.startswith("train/") and np.isscalar(v) and np.isfinite(v)}

    def _on_rollout_end(self):
        values = self.model.rollout_buffer.advantages
        self.output.append({"decisions":self.model.num_timesteps,**self.optimizer(),
                            "advantage_quantiles":np.quantile(values,[.1,.5,.9]).tolist()})

    def _on_step(self):
        return True


def protect():
    paths = json.loads((ROOT/"docs/repository_migration.json").read_text())["unchanged_sha256"]
    artifact = {name:(frozen_feature_digest() if name == "feature_processor.py" else digest(ROOT/name))
                for name in paths if not name.endswith("/paper.json")}
    if any(checksum!=paths[name] for name,checksum in artifact.items()):
        raise ValueError("A protected V1 artifact differs from its registered digest")
    accounts = [DEFAULT/"paper.json",*(DEFAULT/"paper_accounts").glob("B-*.json")]
    return {"research":artifact,"paper":{str(path.relative_to(ROOT)):digest(path) for path in accounts}}


def register(output, splits):
    spec = {"folds":[fold.spec() for fold in splits],"reward":list(REWARD),
            "groups":{key:list(groups) for key,groups in GROUPS.items()},"ppo":PPO_OPTIONS,
            "architecture":ARCH,"cost_multipliers":[0,1,2],"warmup":WARMUP,"episode":EPISODE,
            "checkpoints":list(CHECKPOINTS),"seeds":list(SEEDS),"promotion":PROMOTION,
            "promotion_scope":"50k only; paired seed/fold over control. Confirmation rank is initial mean Sharpe, CAGR tie break.",
            "feature_code_sha256":digest(Path(__file__).with_name("features.py")),
            "source_manifest":digest(DEFAULT/"dataset.json")}
    path = output/"design.json"
    if path.exists() and json.loads(path.read_text())!=spec:
        raise ValueError("Registered V2 design differs")
    if not path.exists():
        write(path,spec)
    print("Registered design",json.dumps(spec),flush=True)


def build(fold, config):
    groups = GROUPS[config]
    features = market(fold.history,groups)
    train_features = features.loc[fold.train.index]
    norm = fit_market(train_features)
    center = None
    if "P" in groups:
        env = ObservationEnv(fold.train,train_features,norm,groups=groups,episode=EPISODE,reward=REWARD)
        rng = np.random.default_rng(371)
        rows = []
        for seed in range(4):
            env.reset(seed=seed)
            for index in range(EPISODE):
                action = rng.uniform(-1,1,env.action_space.shape)
                if index%2==0:
                    action[-1] = 0
                env.step(action)
                rows.append(env.portfolio())
        values = np.asarray(rows)
        center = {"mean":values.mean(axis=0).tolist(),"scale":values.std(axis=0).clip(min=1e-8).tolist(),
                  "simulated_decisions":len(values),"fit_through":norm["fit_through"]}
    return features,norm,center


def make_env(fold, config, prepared, *, training=False, cost=1, neutralize=None):
    features,norm,center = prepared
    kwargs = dict(groups=GROUPS[config],cost=cost,reward=REWARD,portfolio_center=center,neutralize=neutralize)
    if training:
        return ObservationEnv(fold.train,features.loc[fold.train.index],norm,episode=EPISODE,**kwargs)
    return ObservationEnv(fold.history,features,norm,start=fold.evaluation[0],**kwargs)


def scores(output, label, fold, config, prepared, *, model=None, benchmark=None, neutralize=None):
    results = {}
    for cost in ((1,) if neutralize else (0,1,2)):
        env = make_env(fold,config,prepared,cost=cost,neutralize=neutralize)
        run = replay(env,model=model,name=benchmark)
        steps = run["replay"]
        if [row["date"] for row in steps]!=[str(date.date()) for date in fold.evaluation]:
            raise ValueError("V2 replay did not match the registered chronological slice")
        metrics = run["metrics"]
        weights = np.asarray([row["weights"] for row in steps])
        actions = np.asarray([row["action"][-1] for row in steps if row["action"] is not None])
        metrics.update(concentration=float(np.mean((weights**2).sum(axis=1))),
                       zero_intensity_fraction=metrics["zero_intensity"]/len(steps),
                       attempted_without_fill=sum(row["intensity"]>0 and not row["trades"] for row in steps),
                       intensity_quantiles=np.quantile([row["intensity"] for row in steps],[.1,.5,.9]).tolist(),
                       lower_signal_clip_count=int(np.sum(actions==-1)),
                       upper_signal_clip_count=int(np.sum(actions==1)))
        with gzip.open(output/f"{label}-cost{cost}.json.gz","wt",compresslevel=2) as stream:
            json.dump(run,stream,allow_nan=False,separators=(",",":"))
        results[str(cost)] = metrics
    return results


def run(output=OUTPUT):
    import sys
    torch.set_num_threads(1)
    output.mkdir(parents=True,exist_ok=True)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _run(output,sys.platform)


def _run(output, platform):
    provenance = protect()
    integrity = output/"v1-before.json"
    if not integrity.exists():
        write(integrity,provenance)
    splits = list(folds())
    register(output,splits)
    results_path = output/"results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {"runs":[],"benchmarks":{}}
    prepared = {}
    for fold in splits:
        for config in GROUPS:
            prepared[fold.name,config] = build(fold,config)
            _,norm,center = prepared[fold.name,config]
            write(output/f"{fold.name}-{config}-normalizer.json",{"market":norm,"portfolio":center})
        if fold.name not in results["benchmarks"]:
            results["benchmarks"][fold.name] = {
                name:scores(output,f"{fold.name}-benchmark-{name}",fold,"Control",prepared[fold.name,"Control"],benchmark=name)
                for name in BENCHMARKS
            }
            write(results_path,results)

    def train(fold,config,seed):
        spec = prepared[fold.name,config]
        env = make_env(fold,config,spec,training=True)
        prefix = f"{fold.name}-{config}-seed{seed}"
        model = None
        for budget in CHECKPOINTS:
            label = f"{prefix}-{budget}"
            existing = next((row for row in results["runs"] if row["label"]==label),None)
            if existing:
                model = None
                continue
            if model is None:
                previous = output/f"{prefix}-25000.zip"
                if budget>25000:
                    model = PPO.load(previous,env=env,device="cpu")
                else:
                    model = PPO("MlpPolicy",env,seed=seed,device="cpu",**PPO_OPTIONS,
                                policy_kwargs={"net_arch":ARCH})
            callback = Telemetry()
            target = ((budget+PPO_OPTIONS["n_steps"]-1)//PPO_OPTIONS["n_steps"])*PPO_OPTIONS["n_steps"]
            start = perf_counter()
            model.learn(target-model.num_timesteps,reset_num_timesteps=False,callback=callback)
            elapsed = perf_counter()-start
            memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**(2 if platform=="darwin" else 1))
            model.save(output/f"{label}.zip")
            score = scores(output,label,fold,config,spec,model=model)
            write(output/f"{label}-learning.json",{"rollouts":callback.output,"final_optimizer":callback.optimizer()})
            results["runs"].append({"label":label,"fold":fold.name,"config":config,"seed":seed,
                                    "budget":budget,"decisions":model.num_timesteps,"seconds":elapsed,
                                    "rss_high_water_MiB":memory,"parameters":sum(p.numel() for p in model.policy.parameters()),
                                    "observation":env.observation_space.shape[0],"scores":score})
            write(results_path,results)
            print(label,model.num_timesteps,f"{elapsed:.1f}s",f"Sharpe {score['1']['sharpe']}",flush=True)

    for fold in splits:
        for config in GROUPS:
            train(fold,config,SEEDS[0])
    initial = {config:average(find(results,config,42)) for config in GROUPS}
    ranked = sorted((key for key in GROUPS if key!="Control"),
                    key=lambda key:(initial[key]["sharpe"],initial[key]["cagr"]),reverse=True)
    candidates = ["Control",*ranked[:2]]
    write(output/"confirmation-design.json",{"cohorts":candidates,"initial_fold_equal_mean":initial})
    print("Confirming",candidates,flush=True)
    for fold in splits:
        for config in candidates:
            for seed in SEEDS[1:]:
                train(fold,config,seed)
    publish_diagnostics(output,splits,prepared,results,candidates)
    write(output/"v1-after.json",protect())


def find(results, config, seed=None, budget=50000):
    return [row for row in results["runs"] if row["config"]==config and row["budget"]==budget
            and (seed is None or row["seed"]==seed)]


def average(rows, cost="1"):
    return {field:float(np.mean([row["scores"][cost][field] or 0. for row in rows]))
            for field in ("sharpe","cagr","net_return","max_drawdown","turnover","zero_intensity_fraction")}


def promotion(results,candidate):
    by = {(row["config"],row["fold"],row["seed"]):row for name in ("Control",candidate) for row in find(results,name)}
    control = find(results,"Control")
    rows = find(results,candidate)
    if len(rows)!=9 or len(control)!=9:
        raise ValueError("Require all paired seed and fold evaluations")
    lead = average(rows)
    baseline = average(control)
    gaps = [(row["fold"],row["seed"],(row["scores"]["1"]["sharpe"] or 0.)-
             (by["Control",row["fold"],row["seed"]]["scores"]["1"]["sharpe"] or 0.)) for row in rows]
    momentum = [values["Monthly momentum"]["1"] for values in results["benchmarks"].values()]
    threshold = PROMOTION
    folds_won = sum(np.mean([gain for fold,_,gain in gaps if fold==name])>0 for name in {x[0] for x in gaps})
    seeds_won = sum(np.mean([gain for _,seed,gain in gaps if seed==name])>0 for name in SEEDS)
    return {key:bool(value) for key,value in {
        "sharpe_gain":lead["sharpe"]-baseline["sharpe"]>=threshold["min_sharpe_gain"],
        "cagr":lead["cagr"]-baseline["cagr"]>=threshold["min_standard_cagr_gain"],
        "fold_consistency":folds_won>=threshold["min_positive_fold_and_seed_averages"],
        "seed_consistency":seeds_won>=threshold["min_positive_fold_and_seed_averages"],
        "momentum_sharpe":lead["sharpe"]>=np.mean([item["sharpe"] or 0. for item in momentum])-threshold["momentum_max_sharpe_shortfall"],
        "momentum_cagr":lead["cagr"]>=np.mean([item["cagr"] for item in momentum])-threshold["momentum_max_cagr_shortfall"],
        "drawdown":max(row["scores"]["1"]["max_drawdown"] for row in rows)<=threshold["max_drawdown"]
                   and lead["max_drawdown"]-baseline["max_drawdown"]<=threshold["max_mean_drawdown_excess"],
        "double_cost":average(rows,"2")["sharpe"]-average(control,"2")["sharpe"]>=threshold["min_double_cost_sharpe_gain"],
    }.items()}


def publish_diagnostics(output,splits,prepared,results,candidates):
    by_fold = {fold.name:fold for fold in splits}
    sensitivity = []
    # Counterfactual rollouts use the same seed-42 checkpoint and replace one group with its training mean.
    for config in candidates[1:]:
        for row in find(results,config,42):
            model = PPO.load(output/f"{row['label']}.zip",device="cpu")
            fold = by_fold[row["fold"]]
            for group in GROUPS[config]:
                label = f"{row['label']}-neutral-{group}"
                evaluated = scores(output,label,fold,config,prepared[fold.name,config],model=model,neutralize=group)["1"]
                sensitivity.append({"label":row["label"],"fold":fold.name,"config":config,"group":group,
                                    "original":row["scores"]["1"],"neutral":evaluated})
    checks = {name:promotion(results,name) for name in candidates[1:]}
    write(output/"diagnostics.json",sensitivity)
    write(output/"selection.json",{"checks":checks,"promoted":[name for name in checks if all(checks[name].values())],
                                  "confirmed":{name:{cost:average(find(results,name),cost) for cost in ("0","1","2")}
                                               for name in candidates}})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=OUTPUT)
    run(parser.parse_args().directory)

"""Preregistered reward-only screen and confirmation on the PortfolioRL folds."""

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO

from cryptorl.etf.data import digest, write
from cryptorl.paths import ROOT
from portfoliorl.v2.protocol import ARCH, EPISODE, PPO_OPTIONS, PROMOTION, REWARD, SEEDS, folds
from portfoliorl.v2.run import OUTPUT as V2, Telemetry, average, build, find, protect, promotion, scores
from portfoliorl.v3.rewards import Reward, RewardEnv

OUTPUT = ROOT/"runs/etf_v3/development"
CONTROL = Reward(REWARD[0])
FAMILIES = {"T":"turnover","D":"drawdown","L":"downside","V":"second_moment"}
SCREEN = 25000
CONFIRM = 50000
EXTEND = 100000


def read(path):
    return json.loads(path.read_text())


def reserved_seal():
    root = V2.parent/"reserved_2026"
    path = root/"manifest.json"
    manifest = read(path)
    seal = digest(path)
    if seal != (root/"manifest.sha256").read_text().strip():
        raise ValueError("2026 reserve seal mismatch")
    # Only digest the sealed payload bytes. There is no loader or evaluation path.
    files = {name:digest(root/name) for name in manifest["files"]}
    if files != manifest["files"]:
        raise ValueError("2026 reserve payload mismatch")
    return {"manifest_sha256":seal,"files":files,"sessions":manifest["sessions_per_symbol"]}


def artifact_integrity():
    v2 = {str(path.relative_to(ROOT)):digest(path) for path in sorted(V2.rglob("*")) if path.is_file() and path.name!=".lock"}
    return {"v1":protect(),"v2":v2,"reserve":reserved_seal()}


def environment(fold, prepared, terms):
    features,norm,_ = prepared
    return RewardEnv(fold.train,features.loc[fold.train.index],norm,terms=terms,episode=EPISODE)


def calibrate(fold, prepared):
    rng = np.random.default_rng(917)
    env = environment(fold,prepared,CONTROL)
    data = []
    for seed in SEEDS:
        env.reset(seed=seed)
        for _ in range(EPISODE):
            _,_,_,_,row = env.step(rng.uniform(-1,1,6))
            data.append(row)
    base = np.array([row["base"] for row in data])
    vol = base**2
    dd = np.array([row["drawdown_increment"] for row in data])
    turnover = np.array([row["turnover"] for row in data])
    typical = np.median(abs(base[base!=0]))
    centers = dict(turnover=REWARD[0],drawdown=float(.15*typical/np.median(dd[dd>0])),
                   downside=float(.15*typical/np.median(-base[base<0])),
                   second_moment=float(.15*typical/np.median(vol[vol>0])))
    return {"fold":fold.spec(),"decisions":len(data),"coefficients":centers,
            "nonzero_p10_p50_p90":{name:np.quantile(x[x>0],[.1,.5,.9]).tolist() for name,x in
                (("abs_base",abs(base)),("downside",np.maximum(0,-base)),("drawdown",dd),
                 ("turnover",turnover),("second_moment",vol))}}


def isolated(centers):
    return {f"{prefix}{multiplier:g}":Reward(**(asdict(CONTROL)|
                {field:centers[field]*multiplier}))
            for prefix,field in FAMILIES.items()
            for multiplier in ((0,.5,2,4) if prefix=="T" else (.5,1,2))}


class RewardTelemetry(Telemetry):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.actions = Counter()

    def _on_step(self):
        for row in self.locals["infos"]:
            self.rows.append(tuple(row[k] for k in ("base","turnover_penalty","drawdown_penalty",
                                                  "downside_penalty","second_moment_penalty","reward")))
            self.actions["zero_intensity" if row["intensity"]==0 else "positive_intensity"] += 1
        return True

    def audit(self):
        values = np.asarray(self.rows)
        keys = ("base","turnover","drawdown","downside","second_moment","shaped")
        absolute = np.abs(values[:,0]).sum()
        return {"parts":{key:{"p10_p50_p90":np.quantile(column,[.1,.5,.9]).tolist(),
                             "nonzero_fraction":float(np.count_nonzero(column)/len(column)),
                             "sum_over_abs_base":float(column.sum()/absolute) if absolute>0 else 0.}
                         for key,column in zip(keys,values.T)},
                "sampled_intensity":dict(self.actions)}


def main(output=OUTPUT):
    torch.set_num_threads(1)
    output.mkdir(parents=True,exist_ok=True)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(output)


def run(output):
    v2_design = read(V2/"design.json")
    v2 = read(V2/"results.json")
    integrity = artifact_integrity()
    if not (output/"before.json").exists():
        write(output/"before.json",integrity)
    splits = list(folds())
    prepared = {fold.name:build(fold,"Control") for fold in splits}
    calibration = calibrate(splits[0],prepared[splits[0].name])
    configurations = isolated(calibration["coefficients"])
    design = {"folds":[fold.spec() for fold in splits],"ppo":PPO_OPTIONS,"architecture":ARCH,
              "observation":50,"episode":EPISODE,"promotion":PROMOTION,"calibration":calibration,
              "screen":{name:asdict(terms) for name,terms in configurations.items()},
              "control":asdict(CONTROL),"v2_control_results":digest(V2/"results.json"),
              "paired_resume":"Use exact V2 Control checkpoints at 25k. Reload all control and candidate checkpoints with the same PPO.load-to-new-environment procedure at later budgets.",
              "cost_multipliers":[0,1,2],"seeds":list(SEEDS),"budgets":[SCREEN,CONFIRM,EXTEND],
              "selection":"Seed 42 on all folds: screen isolated levels; add three registered pair rules; advance top four to 50k, then top two to seeds 123/456. Rank by matched mean Sharpe then CAGR.",
              "pairs":"Best screened risk family with best turnover; best downside-family winner with best turnover if distinct; best two non-turnover families together. Skip redundant pairs from a zero change.",
              "extension":"Only candidates passing every unchanged V2 gate at 50k and improving mean Sharpe by >=0.05 from their own 25k across all nine runs extend to 100k, with matched Control extension and same promotion gates."}
    if any(design[key]!=v2_design[key] for key in ("folds","ppo","architecture","promotion")):
        raise ValueError("V3 is not matched to the registered V2 controls")
    for fold in splits:
        original = read(V2/f"{fold.name}-Control-normalizer.json")["market"]
        if original != prepared[fold.name][1]:
            raise ValueError("Control normalization changed")
        write(output/f"{fold.name}-normalizer.json",original)
    path = output/"design.json"
    if path.exists() and read(path)!=design:
        raise ValueError("Registered V3 design changed")
    if not path.exists():
        write(path,design)
    print("Registered",json.dumps(design),flush=True)
    results_path = output/"results.json"
    results = read(results_path) if results_path.exists() else {
        "runs":[dict(row,source="matched V2 control") for row in v2["runs"] if row["config"]=="Control"],
        "benchmarks":v2["benchmarks"],
    }
    results["runs"] = [row for row in results["runs"]
                       if not (row.get("source")=="matched V2 control" and row["budget"]!=SCREEN)]
    write(results_path,results)

    def complete(name,terms,seed,budget):
        for fold in splits:
            label = f"{fold.name}-{name}-seed{seed}-{budget}"
            if any(row["label"]==label for row in results["runs"]):
                continue
            spec = prepared[fold.name]
            env = environment(fold,spec,terms)
            if budget==SCREEN:
                model = PPO("MlpPolicy",env,seed=seed,device="cpu",**PPO_OPTIONS,policy_kwargs={"net_arch":ARCH})
            else:
                previous = SCREEN if budget==CONFIRM else CONFIRM
                checkpoint = (V2 if name=="Control" and budget==CONFIRM else output)/f"{fold.name}-{name}-seed{seed}-{previous}.zip"
                if name=="Control" and budget==CONFIRM:
                    expected = integrity["v2"][str(checkpoint.relative_to(ROOT))]
                    if digest(checkpoint)!=expected:
                        raise ValueError("Matched V2 checkpoint changed")
                model = PPO.load(checkpoint,env=env,device="cpu")
            callback = RewardTelemetry()
            target = ((budget+PPO_OPTIONS["n_steps"]-1)//PPO_OPTIONS["n_steps"])*PPO_OPTIONS["n_steps"]
            started = perf_counter()
            model.learn(target-model.num_timesteps,reset_num_timesteps=False,callback=callback)
            elapsed = perf_counter()-started
            model.save(output/f"{label}.zip")
            metrics = scores(output,label,fold,"Control",spec,model=model)
            write(output/f"{label}-learning.json",{"reward":callback.audit(),"final_optimizer":callback.optimizer(),
                                                   "rollouts":callback.output})
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**(2 if sys.platform=="darwin" else 1))
            results["runs"].append({"label":label,"fold":fold.name,"config":name,"seed":seed,"budget":budget,
                                    "decisions":model.num_timesteps,"seconds":elapsed,"rss_high_water_MiB":rss,
                                    "observation":50,"parameters":sum(param.numel() for param in model.policy.parameters()),
                                    "reward":asdict(terms),"scores":metrics})
            write(results_path,results)
            print(label,model.num_timesteps,f"{elapsed:.1f}s",f"Sharpe {metrics['1']['sharpe']}",flush=True)

    def ranked(names,budget):
        def key(name):
            means = average(find(results,name,42,budget))
            return means["sharpe"],means["cagr"]
        return sorted(names,key=key,reverse=True)

    for name,terms in configurations.items():
        complete(name,terms,42,SCREEN)
    winners = {family:ranked([name for name in configurations if name.startswith(family)],SCREEN)[0]
               for family in FAMILIES}
    risk = ranked([winners[family] for family in ("D","L","V")],SCREEN)
    pairs = dict.fromkeys([(winners["T"],risk[0]),(winners["T"],winners["L"]),tuple(risk[:2])])
    combinations = {}
    for left,right in pairs:
        combined = asdict(CONTROL)
        for name in (left,right):
            field = FAMILIES[name[0]]
            combined[field] = getattr(configurations[name],field)
        terms = Reward(**combined)
        if terms not in configurations.values() and terms not in combinations.values():
            combinations[f"{left}+{right}"] = terms
    write(output/"pairs.json",{"family_winners":winners,"configs":{name:asdict(terms) for name,terms in combinations.items()}})
    print("Pair configurations",json.dumps({name:asdict(value) for name,value in combinations.items()}),flush=True)
    for name,terms in combinations.items():
        complete(name,terms,42,SCREEN)
    configurations.update(combinations)
    second = ranked(configurations,SCREEN)[:4]
    write(output/"seed42-50k-plan.json",second)
    for name in second:
        complete(name,configurations[name],42,CONFIRM)
    candidates = ranked(second,CONFIRM)[:2]
    write(output/"confirmation-plan.json",candidates)
    print("Confirmation",candidates,flush=True)
    for seed in SEEDS:
        complete("Control",CONTROL,seed,CONFIRM)
    for name in candidates:
        for seed in SEEDS[1:]:
            complete(name,configurations[name],seed,SCREEN)
            complete(name,configurations[name],seed,CONFIRM)
    checks = {name:promotion(results,name) for name in candidates}
    passed = [name for name in checks if all(checks[name].values())]
    extension = [name for name in passed if average(find(results,name,budget=CONFIRM))["sharpe"]-
                 average(find(results,name,budget=SCREEN))["sharpe"]>=.05]
    write(output/"extension-plan.json",extension)
    extension_checks = {}
    if extension:
        for seed in SEEDS:
            complete("Control",CONTROL,seed,EXTEND)
            for name in extension:
                complete(name,configurations[name],seed,EXTEND)
        # The V2 promotion function analyzes its registered 50k cohort; map the extended slice to it.
        extended = {**results,"runs":[dict(row,budget=CONFIRM) for row in results["runs"] if row["budget"]==EXTEND]}
        extension_checks = {name:promotion(extended,name) for name in extension}
    write(output/"selection.json",{"checks":checks,"passed":passed,"extended":extension,
                                   "extension_checks":extension_checks,
                                   "profiles":{name:{cost:average(find(results,name,budget=CONFIRM),cost) for cost in ("0","1","2")}
                                               for name in ["Control",*candidates]}})
    write(output/"after.json",artifact_integrity())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=OUTPUT)
    main(parser.parse_args().directory)

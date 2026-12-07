"""Audit PPO defaults, archived telemetry, and controlled continuation."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import stable_baselines3
import torch

from cryptorl.etf.data import DEFAULT, write
from portfoliorl.v2.run import build, make_env
from portfoliorl.v3.run import OUTPUT as V3
from portfoliorl.v4.stage_a import OUTPUT
from portfoliorl.v4.training import Capture, MeasuredPPO, Settings, fold_map, horizon, resume
from portfoliorl.v4.search import agg, read, selected_rows

SHORT=25600
FOLLOW=50176


def catalog():
    archives = {}
    for generation,root in (("V1",DEFAULT/"development"),("V3",V3)):
        learning = sorted(root.glob("*learning.json"))
        rows=[(path,read(path)) for path in learning]
        for path,row in rows:
            out=row.get("optimizer",row.get("final_optimizer",{}))
            out=dict(out) | {"label":path.name.removesuffix("-learning.json")}
            archives.setdefault(generation,[]).append(out)
    return archives


def equal_optimizer(left,right):
    if isinstance(left,torch.Tensor):
        return torch.equal(left,right)
    if isinstance(left,dict):
        return left.keys()==right.keys() and all(equal_optimizer(left[key],right[key]) for key in left)
    if isinstance(left,(tuple,list)):
        return len(left)==len(right) and all(equal_optimizer(a,b) for a,b in zip(left,right))
    return left==right


def compare(output):
    torch.set_num_threads(1)
    folder=output/"runs/Control/seed42-2015-16"
    fold=fold_map()["2015-16"]
    prepared=build(fold,"Control")
    baseline=MeasuredPPO.load(folder/f"{FOLLOW}.zip",device="cpu")
    start=MeasuredPPO.load(folder/f"{SHORT}.zip",device="cpu")
    path=output/"continuation"
    path.mkdir(exist_ok=True)
    rows={}
    for exact,label in ((True,"exact_snapshot"),(False,"ordinary_sb3_reload")):
        isolated=path/label
        isolated.mkdir(exist_ok=True)
        env=make_env(fold,"Control",prepared,training=True)
        model=resume(folder/str(SHORT),env,exact=exact)
        initial_adam=equal_optimizer(model.policy.optimizer.state_dict(),start.policy.optimizer.state_dict())
        initial_weight=equal_optimizer(model.policy.state_dict(),start.policy.state_dict())
        market_start = model.get_env().envs[0].unwrapped.__dict__.get("i")
        if not (isolated/f"{FOLLOW}.json").exists():
            visits=read(folder/f"{SHORT}.json")["session_visits"]
            model.learn(FOLLOW-SHORT,reset_num_timesteps=False,callback=Capture((FOLLOW,),isolated,visits))
        else:
            model=MeasuredPPO.load(isolated/f"{FOLLOW}.zip",device="cpu")
        delta=max(float(torch.max(torch.abs(v-baseline.policy.state_dict()[k])))
                  for k,v in model.policy.state_dict().items())
        eq_adam=equal_optimizer(model.policy.optimizer.state_dict(),baseline.policy.optimizer.state_dict())
        if exact and (delta!=0 or not eq_adam):
            raise ValueError("Continuation does not reproduce uninterrupted CPU training")
        from portfoliorl.v2.run import scores
        metrics=scores(isolated,str(FOLLOW),fold,"Control",prepared,model=model)
        rows[label]={"initial_equal_adam":initial_adam,"initial_equal_weights":initial_weight,
                     "initial_environment_index":market_start,"final_weights_max_abs_difference":delta,
                     "final_equal_adam":eq_adam,"final_timestep":model.num_timesteps,"scores":metrics,
                     "gradient_updates":model.gradient_updates}
    rows["uninterrupted"]={"scores":read(folder/f"financial-{FOLLOW}.json")["scores"],
                           "gradient_updates":baseline.gradient_updates,"final_timestep":baseline.num_timesteps}
    write(output/"continuation.json",rows)
    return rows


def audit(output):
    path=output/"runs/Control/seed42-2015-16/25600.zip"
    model=MeasuredPPO.load(path,device="cpu")
    optimizer=model.policy.optimizer
    result={
        "sb3_version":stable_baselines3.__version__,"torch_version":str(torch.__version__),
        "incumbent_settings":asdict(Settings()),"actual_learning_rate":model.lr_schedule(1.),
        "value_clipping":model.clip_range_vf,
        "normalize_advantage":model.normalize_advantage,"reward_normalization":model._vec_normalize_env is not None,
        "action_distribution":type(model.policy.action_dist).__name__,
        "activation":model.policy.activation_fn.__name__,"initial_log_std":model.policy.log_std_init,
        "initial_std":float(np.exp(model.policy.log_std_init)),"orthogonal_initialization":model.policy.ortho_init,
        "announced_lr_clock":250880,"action_squashed":model.policy.squash_output,
        "optimizer":{"name":type(optimizer).__name__,"defaults":{k:v for k,v in optimizer.defaults.items()
                                                                if isinstance(v,(str,int,float,bool,tuple)) or v is None}},
        "horizon":horizon(model.gamma,model.gae_lambda),"episode":{"length":252,
          "sampling":"Uniform valid chronological starts, independent environment generator, reset to cash; end is time-limit truncation for PPO bootstrapping."},
        "original":catalog(),
    }
    write(output/"ppo-audit.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=OUTPUT)
    args=parser.parse_args()
    audit(args.directory)
    result=compare(args.directory)
    print(json.dumps({key:{"sharpe":value["scores"]["1"]["sharpe"],
                          "weights_max_abs_diff":value.get("final_weights_max_abs_difference")}
                      for key,value in result.items()},indent=2))

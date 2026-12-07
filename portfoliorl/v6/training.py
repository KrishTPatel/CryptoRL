"""PPO or recurrent PPO with chronological evaluation and exact checkpoints."""

import gzip
import json
import pickle
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from sb3_contrib import RecurrentPPO

from cryptorl.etf.data import write
from cryptorl.etf.evaluate import metrics
from portfoliorl.v2.run import build,make_env
from portfoliorl.v4.training import Capture,MeasuredPPO,Settings,apply_snapshot
from portfoliorl.v5.track_b import dev_folds
from portfoliorl.v6.architecture import Architecture

BUDGETS=(25600,50176,74752,100352)
LONG=250880

class MeasuredRecurrent(RecurrentPPO):
    def train(self):
        grads=[]
        updates=0
        original=torch.nn.utils.clip_grad_norm_
        def clip(*args,**kwargs):
            norm=original(*args,**kwargs)
            grads.append(float(norm))
            return norm
        def step(*_):
            nonlocal updates
            updates+=1
        handle=self.policy.optimizer.register_step_post_hook(step)
        torch.nn.utils.clip_grad_norm_=clip
        try:
            super().train()
        finally:
            handle.remove()
            torch.nn.utils.clip_grad_norm_=original
        self.gradient_updates=getattr(self,"gradient_updates",0)+updates
        self.logger.record("train/gradient_norm_mean",float(np.mean(grads)) if grads else 0.)
        self.logger.record("train/gradient_norm_max",max(grads,default=0.))
        self.logger.record("train/actual_minibatches",updates)

    def save(self,*args,**kwargs):
        # RecurrentPPO._setup_model resets working cells on load.
        self.continuation_lstm=self._last_lstm_states
        return super().save(*args,**kwargs)

def restore(base,env,recurrent):
    kind=MeasuredRecurrent if recurrent else MeasuredPPO
    model=kind.load(base.with_suffix(".zip"),env=env,device="cpu",force_reset=False)
    with base.with_suffix(".state").open("rb") as stream:
        apply_snapshot(model,pickle.load(stream))
    if recurrent:
        model._last_lstm_states=model.continuation_lstm
    return model

def replay_policy(env,model,reset_interval=None):
    obs,_=env.reset()
    recurrent=isinstance(model,RecurrentPPO)
    state=None
    result=[]
    for index in range(env.last-env.i):
        prior=state
        reset=index==0 or (reset_interval is not None and index%reset_interval==0)
        started=perf_counter()
        if recurrent:
            action,state=model.predict(obs,state=prior,episode_start=np.array([reset]),deterministic=True)
        else:
            action,_=model.predict(obs,deterministic=True)
        elapsed=perf_counter()-started
        obs,_,_,_,info=env.step(action)
        result.append({**info,"inference_seconds":elapsed})
    measures=metrics(result,env.symbols)
    weights=np.asarray([row["weights"] for row in result])
    intensity=np.asarray([row["intensity"] for row in result])
    action=np.asarray([row["action"] for row in result])
    measures.update(concentration=float(np.square(weights).sum(axis=1).mean()),
                    zero_intensity_fraction=float(np.mean(intensity==0)),
                    full_intensity_fraction=float(np.mean(intensity==1)),
                    intensity_quantiles=np.quantile(intensity,[.1,.5,.9]).tolist(),
                    lower_signal_clip_count=int(np.sum(action[:,-1]<=-1)),
                    upper_signal_clip_count=int(np.sum(action[:,-1]>=1)),
                    mean_inference_ms=float(1000*np.mean([row["inference_seconds"] for row in result])))
    return {"metrics":measures,"replay":result}

def evaluation(folder,budget,fold,features,model):
    result={}
    for cost in (0,1,2):
        env=make_env(fold,"Control",features,cost=cost)
        rows=replay_policy(env,model)
        if [row["date"] for row in rows["replay"]]!=[str(day.date()) for day in fold.evaluation]:
            raise ValueError("V6 evaluation dates changed")
        with gzip.open(folder/f"{budget}-cost{cost}.json.gz","wt",compresslevel=2) as stream:
            json.dump(rows,stream,allow_nan=False,separators=(",",":"))
        result[str(cost)]=rows["metrics"]
    return result

def parameter_counts(policy):
    named=dict(policy.named_parameters())
    counts={"total":sum(p.numel() for p in named.values()),
            "actor":sum(p.numel() for k,p in named.items() if k.startswith(("action_net","mlp_extractor.policy_net","lstm_actor"))),
            "critic":sum(p.numel() for k,p in named.items() if k.startswith(("value_net","mlp_extractor.value_net","lstm_critic"))),
            "distribution":named["log_std"].numel()}
    counts["shared"]=counts["total"]-counts["actor"]-counts["critic"]-counts["distribution"]
    return counts

def run_cell(task):
    start=perf_counter()
    cpu=process_time()
    root,name,config,seed,fold_name,budgets=task
    torch.set_num_threads(1)
    fold=dev_folds()[fold_name]
    folder=Path(root)/"runs"/name/f"seed{seed}-{fold_name}"
    folder.mkdir(parents=True,exist_ok=True)
    spec=build(fold,"Control")
    env=make_env(fold,"Control",spec,training=True)
    prior=max((int(p.stem) for p in folder.glob("*.state") if p.with_suffix(".json").exists()
               and int(p.stem)<=max(budgets)),default=0)
    algorithm=MeasuredRecurrent if config.lstm else MeasuredPPO
    if prior<max(budgets):
        if prior:
            model=restore(folder/str(prior),env,config.lstm)
            visits=json.loads((folder/f"{prior}.json").read_text())["session_visits"]
        else:
            model=algorithm("MlpLstmPolicy" if config.lstm else "MlpPolicy",env,seed=seed,device="cpu",
                            policy_kwargs=config.kwargs(),**Settings().options())
            visits={}
        model.learn(max(budgets)-prior,reset_num_timesteps=False,callback=Capture(budgets,folder,visits))
    cells=[]
    for budget in budgets:
        path=folder/f"financial-{budget}.json"
        if not path.exists():
            model=algorithm.load(folder/f"{budget}.zip",device="cpu")
            write(path,{"scores":evaluation(folder,budget,fold,spec,model),"parameters":parameter_counts(model.policy)})
        cells.append({"name":name,"seed":seed,"fold":fold_name,"budget":budget,
                      "training":json.loads((folder/f"{budget}.json").read_text()),**json.loads(path.read_text())})
    return cells,{"name":name,"fold":fold_name,"seed":seed,"budget":max(budgets),
                  "cpu_seconds":process_time()-cpu,"wall_seconds":perf_counter()-start}

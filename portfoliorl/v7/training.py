"""Match PPO and evaluation exactly while recording training experience."""
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd
import torch

from cryptorl.etf.data import write
from portfoliorl.v2.features import fit_market, market
from portfoliorl.v2.protocol import ARCH, folds
from portfoliorl.v2.run import build, make_env, scores
from portfoliorl.v4.training import Capture, MeasuredPPO, Settings, resume
from portfoliorl.v7.data import auxiliary_for_fold, block_path, verified
from portfoliorl.v7.environment import DiversityEnv

BUDGETS = (25600,50176,74752,100352)
LONG = 250880
SYNTHETIC_SEED = 7063
SYNTHETIC_PATHS = 48
EXPERIENCE_FIELDS = ("path","decisions","current","episodes","fee","slip","episode")


@lru_cache(maxsize=1)
def fold_map():
    return {fold.name:fold for fold in folds()}


@lru_cache(maxsize=12)
def paths(data_dir, fold_name, history, synthetic_block, auxiliary):
    fold = fold_map()[fold_name]
    original_features,norm,center = build(fold,"Control")
    frame = fold.train
    features = original_features.loc[frame.index]
    if history == "expanded":
        earlier = verified(data_dir,"earlier")
        if earlier is None or earlier.index[-1]>=frame.index[0]:
            raise ValueError("Earlier history is missing or overlaps frozen archive")
        frame = pd.concat((earlier,frame))
        features = market(frame,())
        norm = fit_market(features)
    sources = {"original":(frame,features)}
    if auxiliary:
        auxiliary_frame = verified(data_dir,"auxiliary")
        if auxiliary_frame is None:
            raise ValueError("Auxiliary history unavailable")
        aux = auxiliary_for_fold(auxiliary_frame,fold.train)
        sources["auxiliary"] = (aux,market(aux,()))
    if synthetic_block:
        rng = np.random.default_rng(SYNTHETIC_SEED+synthetic_block)
        for index in range(SYNTHETIC_PATHS):
            synthetic,_ = block_path(fold.train,synthetic_block,rng)
            sources[f"synthetic{index:02}"] = (synthetic,market(synthetic,()))
    if any(item.index.max()>fold.train.index.max() for item,_ in sources.values()):
        raise ValueError("A training path exceeded the fold cutoff")
    return sources,(original_features,norm,center)


class DiversityCapture(Capture):
    def __init__(self,budgets,folder,prior=None):
        self.exposures = Counter((prior or {}).get("exposures",{}))
        self.regimes = Counter((prior or {}).get("regimes",{}))
        super().__init__(budgets,folder,(prior or {}).get("visits",{}))

    def _on_step(self):
        for info in self.locals["infos"]:
            self.visits[f"{info['training_path']}|{info['decision']}"] += 1
            self.regimes[info["training_regime"]] += 1
            self.exposures[info["training_path"]] += 1
        return True

    def capture(self):
        env = self.model.get_env().envs[0].unwrapped
        self.model.v7_training_state = {key:getattr(env,key) for key in EXPERIENCE_FIELDS}
        pending = self.num_timesteps in self.budgets and not (self.folder/f"{self.num_timesteps}.json").exists()
        super().capture()
        if pending:
            path = self.folder/f"{self.num_timesteps}.json"
            result = json.loads(path.read_text())
            real = {key.split("|",1)[1] for key in self.visits if not key.startswith("synthetic")}
            synthetic = sum(v for k,v in self.exposures.items() if k.startswith("synthetic"))
            aux = self.exposures["auxiliary"]
            result.update(unique_training_sessions=len(real),repeated_decisions=self.num_timesteps-synthetic-len(real),
                          original_basket_decisions=self.exposures["original"],auxiliary_basket_decisions=aux,
                          synthetic_decisions=synthetic,unique_auxiliary_sessions=sum(k.startswith("auxiliary|") for k in self.visits),
                          unique_original_sessions=sum(k.startswith("original|") for k in self.visits),
                          pre2010_decisions=sum(v for k,v in self.visits.items() if k.startswith("original|") and k[9:19]<"2010-01-01"),
                          episode_log=env.episodes,regime_visits=dict(self.regimes),path_visits=dict(self.exposures))
            write(path,result)


def restore(path, env):
    model = resume(path,env)
    state = model.v7_training_state
    env.activate(state["path"])
    for key,value in state.items():
        setattr(env,key,value)
    return model


def run_cell(task):
    clock,cpu = perf_counter(),process_time()
    root,name,design,seed,fold_name,budgets = task
    torch.set_num_threads(1)
    root = Path(root)
    fold = fold_map()[fold_name]
    src,prepared = paths(root/"data",fold_name,design.history,design.block if design.synthetic else 0,bool(design.auxiliary))
    env = DiversityEnv(src,prepared[1],design)
    folder = root/"runs"/name/f"seed{seed}-{fold_name}"
    folder.mkdir(parents=True,exist_ok=True)
    config = {"design":asdict(design),"normalizer":prepared[1],"seed":seed,"fold":fold.spec()}
    path = folder/"settings.json"
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(config)):
        raise ValueError("Training configuration or normalizer changed")
    if not path.exists():
        write(path,config)
    prior = max((int(p.stem) for p in folder.glob("*.state") if p.with_suffix(".json").exists()
                 and int(p.stem)<=max(budgets)),default=0)
    if prior<max(budgets):
        details = None
        if prior:
            model = restore(folder/str(prior),env)
            details = json.loads((folder/f"{prior}.json").read_text())
            details = {"visits":details["session_visits"],"exposures":details["path_visits"],"regimes":details["regime_visits"]}
        else:
            model = MeasuredPPO("MlpPolicy",env,seed=seed,device="cpu",policy_kwargs={"net_arch":ARCH},**Settings().options())
        model.learn(max(budgets)-prior,reset_num_timesteps=False,callback=DiversityCapture(budgets,folder,details))
    results = []
    for budget in budgets:
        path = folder/f"financial-{budget}.json"
        if not path.exists():
            model = MeasuredPPO.load(folder/f"{budget}.zip",device="cpu")
            write(path,scores(folder,str(budget),fold,"Control",prepared,model=model))
        results.append({"name":name,"seed":seed,"fold":fold_name,"budget":budget,
                       "training":json.loads((folder/f"{budget}.json").read_text()),"scores":json.loads(path.read_text())})
    return results,{"name":name,"fold":fold_name,"seed":seed,"budget":max(budgets),
                    "cpu_seconds":process_time()-cpu,"wall_seconds":perf_counter()-clock}

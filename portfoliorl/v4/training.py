"""Standard PPO with counted optimizer steps and exact CPU continuation."""

from collections import Counter
from dataclasses import asdict, dataclass
import json
from math import log
from pathlib import Path
import pickle
import random
from time import perf_counter

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from cryptorl.etf.data import write
from portfoliorl.v2.protocol import ARCH, EPISODE, PPO_OPTIONS, folds
from portfoliorl.v2.run import build, make_env, scores


A_BUDGETS = (12288,25600,50176,74752,100352,150528,200704,250880)
SCREEN = (25600,50176,100352)
SCHEDULE_HORIZON = 250880
COSTS = (0,1,2)


@dataclass(frozen=True)
class Settings:
    lr_factor: float = 1.
    schedule: str = "constant"
    gamma: float = PPO_OPTIONS["gamma"]
    gae_lambda: float = PPO_OPTIONS["gae_lambda"]
    ent_coef: float = PPO_OPTIONS["ent_coef"]
    clip_range: float = PPO_OPTIONS["clip_range"]
    n_steps: int = PPO_OPTIONS["n_steps"]
    batch_size: int = PPO_OPTIONS["batch_size"]
    n_epochs: int = PPO_OPTIONS["n_epochs"]
    target_kl: float | None = None
    max_grad_norm: float = .5
    vf_coef: float = .5

    def options(self):
        result = asdict(self)
        factor = result.pop("lr_factor")
        schedule = result.pop("schedule")
        rate = PPO_OPTIONS["learning_rate"]*factor
        result["learning_rate"] = rate if schedule=="constant" else Schedule(rate,.1 if schedule=="floor" else 0.)
        return result

    def validate(self,budgets):
        if any(budget%self.n_steps for budget in budgets) or self.n_steps%self.batch_size:
            raise ValueError("Budgets and minibatches must align with complete PPO rollouts")
        if self.schedule not in ("constant","linear","floor") or not (0<self.gamma<1 and 0<self.gae_lambda<=1):
            raise ValueError("Invalid schedule or credit horizon")


@dataclass(frozen=True)
class Schedule:
    start: float
    floor: float

    def __call__(self, progress):
        return self.start*(self.floor+(1-self.floor)*min(1.,max(0.,progress)))


def horizon(gamma,gae):
    return {"discount_horizon":1/(1-gamma),"discount_half_life":log(.5)/log(gamma),
            "gae_horizon":1/(1-gamma*gae),"gae_half_life":log(.5)/log(gamma*gae)}


class MeasuredPPO(PPO):
    def _update_current_progress_remaining(self,num_timesteps,total_timesteps):
        # Fix the LR clock before screening and keep the same endpoint on extension.
        self._current_progress_remaining = max(0.,1-num_timesteps/SCHEDULE_HORIZON)

    def train(self):
        grads = []
        updates = 0
        original = torch.nn.utils.clip_grad_norm_

        def norm(*args,**kwargs):
            value = original(*args,**kwargs)
            grads.append(float(value))
            return value

        def counted(*_):
            nonlocal updates
            updates += 1

        hook = self.policy.optimizer.register_step_post_hook(counted)
        torch.nn.utils.clip_grad_norm_ = norm
        try:
            super().train()
        finally:
            torch.nn.utils.clip_grad_norm_ = original
            hook.remove()
        self.gradient_updates = getattr(self,"gradient_updates",0)+updates
        self.logger.record("train/gradient_norm_mean",float(np.mean(grads)) if grads else 0.)
        self.logger.record("train/gradient_norm_max",max(grads,default=0.))
        self.logger.record("train/actual_minibatches",updates)


FIELDS = ("i","last","cash","equity","peak","drawdown","recent_turnover","recent_cost","age","shares","basis",
          "mark_history","_np_random","_np_random_seed")
MONITOR_FIELDS = ("rewards","needs_reset","total_steps","episode_returns","episode_lengths","episode_times","current_reset_info","t_start")


def rng_snapshot(model):
    vec = model.get_env()
    monitor = vec.envs[0]
    env = monitor.unwrapped
    return {"random":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),
            "market":{key:getattr(env,key) for key in FIELDS},
            "action_rng":env.action_space.np_random.bit_generator.state,
            "monitor":{key:getattr(monitor,key) for key in MONITOR_FIELDS},
            "vec_seeds":vec._seeds,"vec_options":vec._options}


def apply_snapshot(model,state):
    vec = model.get_env()
    monitor = vec.envs[0]
    env = monitor.unwrapped
    for key,value in state["market"].items():
        setattr(env,key,value)
    for key,value in state["monitor"].items():
        setattr(monitor,key,value)
    env.action_space.np_random.bit_generator.state = state["action_rng"]
    vec._seeds,vec._options=state["vec_seeds"],state["vec_options"]
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def save(model, base):
    state = rng_snapshot(model)
    model.save(base.with_suffix(".zip"))
    with base.with_suffix(".state").open("wb") as stream:
        pickle.dump(state,stream)
    # Restore global generators without mutating the continuing environment.
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def resume(path,env,exact=True):
    policy = MeasuredPPO.load(path.with_suffix(".zip"),env=env,device="cpu",force_reset=not exact)
    if exact:
        with path.with_suffix(".state").open("rb") as stream:
            apply_snapshot(policy,pickle.load(stream))
    return policy


class Capture(BaseCallback):
    def __init__(self,budgets,folder,visits=None):
        super().__init__()
        self.budgets,self.folder = budgets,folder
        self.visits = Counter(visits or {})
        self.rollouts = []
        self.previous = None
        self.started = perf_counter()

    def _on_step(self):
        self.visits.update(row["decision"] for row in self.locals["infos"])
        return True

    def _on_rollout_end(self):
        buf=self.model.rollout_buffer
        quantiles=lambda values:np.quantile(values,[.1,.5,.9]).tolist()
        self.previous={"decisions":self.num_timesteps,"advantage":quantiles(buf.advantages),"reward":quantiles(buf.rewards),
                       "raw_intensity":quantiles(buf.actions[..., -1]),
                       "raw_action_quantiles":np.quantile(buf.actions.reshape(-1,6),[.1,.5,.9],axis=0).tolist(),
                       "raw_nonpositive_intensity":float(np.mean(buf.actions[...,-1]<=0)),
                       "raw_full_intensity":float(np.mean(buf.actions[...,-1]>=1))}

    def capture(self):
        if self.previous is not None:
            logger=self.model.logger.name_to_value
            row=dict(self.previous)
            row.update({key.removeprefix("train/"):float(value) for key,value in logger.items()
                        if key.startswith("train/") and np.isscalar(value) and np.isfinite(value)})
            self.rollouts.append(row)
            self.previous=None
        if self.num_timesteps in self.budgets and not (self.folder/f"{self.num_timesteps}.json").exists():
            base=self.folder/str(self.num_timesteps)
            save(self.model,base)
            write(base.with_suffix(".json"),{"decisions":self.num_timesteps,"gradient_updates":self.model.gradient_updates,
                 "unique_training_sessions":len(self.visits),"repeated_decisions":self.num_timesteps-len(self.visits),
                 "session_visits":dict(self.visits),"learning_seconds":perf_counter()-self.started,
                 "last_rollout":self.rollouts[-1] if self.rollouts else None})
            if self.rollouts:
                write(self.folder/f"telemetry-{self.num_timesteps}.json", self.rollouts)
                self.rollouts=[]

    def _on_rollout_start(self):
        self.capture()

    def _on_training_end(self):
        self.capture()


def fold_map():
    return {item.name:item for item in folds()}


def execute(task):
    torch.set_num_threads(1)
    root,name,options,seed,fold_name,budgets=task
    settings=Settings(**options)
    settings.validate(budgets)
    folder=Path(root)/"runs"/name/f"seed{seed}-{fold_name}"
    folder.mkdir(parents=True,exist_ok=True)
    specfile=folder/"settings.json"
    if specfile.exists() and json.loads(specfile.read_text())!=options:
        raise ValueError("Checkpoint settings changed")
    if not specfile.exists():
        write(specfile,options)
    fold=fold_map()[fold_name]
    prepared=build(fold,"Control")
    env=make_env(fold,"Control",prepared,training=True)
    prior=max((int(path.stem) for path in folder.glob("*.state")
               if path.with_suffix(".json").exists() and int(path.stem)<=max(budgets)),default=0)
    if prior<max(budgets):
        if prior:
            model=resume(folder/str(prior),env)
            visits=json.loads((folder/f"{prior}.json").read_text())["session_visits"]
        else:
            model=MeasuredPPO("MlpPolicy",env,seed=seed,device="cpu",
                              policy_kwargs={"net_arch":ARCH},**settings.options())
            visits={}
        model.learn(max(budgets)-prior,reset_num_timesteps=False,callback=Capture(budgets,folder,visits))
    output=[]
    for budget in budgets:
        path=folder/f"financial-{budget}.json"
        if not path.exists():
            model=MeasuredPPO.load(folder/f"{budget}.zip",device="cpu")
            metric=scores(folder,str(budget),fold,"Control",prepared,model=model)
            extra=raw_action_diagnostics(fold,prepared,model,folder,budget)
            write(path,{"scores":metric,"actions":extra})
        result=json.loads(path.read_text())
        output.append({"name":name,"seed":seed,"fold":fold_name,"budget":budget,
                       "training":json.loads((folder/f"{budget}.json").read_text()),**result})
    return output


def raw_action_diagnostics(fold,prepared,model,folder,budget):
    import gzip
    from cryptorl.etf.env import project
    env=make_env(fold,"Control",prepared)
    with gzip.open(folder/f"{budget}-cost1.json.gz","rt") as stream:
        records=json.load(stream)["replay"]
    obs,_=env.reset()
    raw,targets,intensity=[],[],[]
    for row in records:
        tensor,_=model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            gaussian=model.policy.get_distribution(tensor).distribution
            mean=gaussian.mean[0].cpu().numpy()
        action=np.asarray(row["action"])
        np.testing.assert_allclose(mean.clip(-1,1),action,rtol=0,atol=2e-6)
        raw.append(mean.tolist())
        targets.append(project(action[:-1]).tolist())
        intensity.append(float(max(0,action[-1])))
        obs,_,_,_,actual=env.step(action)
        if abs(actual["equity"]-row["equity"])>1e-7:
            raise ValueError("Raw-action audit disagrees with replay accounting")
    raw=np.asarray(raw)
    stages=np.asarray(intensity)
    std=torch.exp(model.policy.log_std).detach().cpu().numpy()
    entropy=float(np.sum(np.log(std)+.5*np.log(2*np.pi*np.e)))
    write(folder/f"raw-{budget}.json",{"raw_gaussian_means":raw.tolist(),"transformed_targets":targets,
                                      "intensities":intensity,"sessions":[row["decision"] for row in records]})
    return {"mean_quantiles":np.quantile(raw,[.1,.5,.9],axis=0).tolist(),
            "gaussian_std":std.tolist(),"gaussian_entropy":entropy,
            "lower_clip_fraction":float(np.mean(raw[:,-1]<=-1)), "upper_clip_fraction":float(np.mean(raw[:,-1]>=1)),
            "zero_fraction":float(np.mean(stages==0)),"full_fraction":float(np.mean(stages==1)),
            "intermediate_fraction":float(np.mean((stages>0)&(stages<1))),
            "target_hhi":float(np.mean(np.square(targets).sum(axis=1)))}

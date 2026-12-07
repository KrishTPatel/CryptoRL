"""Audited off-policy training with exact state and replay continuation."""
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import pickle
from time import perf_counter, process_time

import numpy as np
import torch
from sb3_contrib import TQC
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import NormalActionNoise

from cryptorl.etf.data import write
from portfoliorl.v2.run import build, make_env, scores
from portfoliorl.v4.training import apply_snapshot, rng_snapshot
from portfoliorl.v7.environment import Design, DiversityEnv
from portfoliorl.v7.training import BUDGETS, LONG, fold_map, paths

PILOT = 8192
ALGORITHMS = {"SAC":SAC,"TD3":TD3,"TQC":TQC}


@dataclass(frozen=True)
class Configuration:
    family: str
    rate: float = .0003
    gamma: float = .995
    batch: int = 128
    buffer: int = 50000
    warmup: int = 2048
    frequency: int = 4
    gradients: int = 1
    tau: float = .005
    entropy: str | float = "auto_0.1"
    noise: float = .10
    bootstrap: bool = False

    def options(self):
        actor = {"pi":[64,64],"qf":[64,64]}
        kwargs = {"net_arch":actor,"activation_fn":torch.nn.Tanh}
        options = {"learning_rate":self.rate,"gamma":self.gamma,"batch_size":self.batch,
                   "buffer_size":self.buffer,"learning_starts":self.warmup,"tau":self.tau,
                   "train_freq":self.frequency,"gradient_steps":self.gradients,
                   "replay_buffer_class":AuditedReplay,"policy_kwargs":kwargs}
        if self.family=="TD3":
            options["action_noise"] = NormalActionNoise(np.zeros(6),np.full(6,self.noise))
        else:
            options["ent_coef"] = self.entropy
        if self.family=="TQC":
            kwargs.update(n_critics=2,n_quantiles=15)
            options["top_quantiles_to_drop_per_net"] = 2
        return options


class AuditedReplay(ReplayBuffer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.n_envs!=1 or self.optimize_memory_usage:
            raise ValueError("V8 audit expects one environment and explicit next observations")
        self.dates = np.zeros(self.buffer_size,dtype=np.int32)
        self.synthetic = np.zeros(self.buffer_size,dtype=bool)
        self.inserted = np.zeros(self.buffer_size,dtype=np.int64)
        self.sampled = np.zeros(self.buffer_size,dtype=np.int64)
        self.total = 0
        self.visits = Counter()
        self.sample_total = 0
        self.sample_age_sum = 0
        self.training_intensity = np.zeros(3,dtype=np.int64)

    def add(self,obs,next_obs,action,reward,done,infos):
        info, = infos
        date = int(info["decision"].replace("-",""))
        synthetic = info.get("training_path","").startswith("synthetic")
        i = self.pos
        self.dates[i],self.synthetic[i] = date,synthetic
        self.total += 1
        self.inserted[i],self.sampled[i] = self.total,0
        self.visits[("synthetic|" if synthetic else "real|")+info["decision"]] += 1
        signal = action[0,-1]
        self.training_intensity[0 if signal<=0 else 2 if signal>=1 else 1] += 1
        super().add(obs,next_obs,action,reward,done,infos)

    def _get_samples(self,batch_inds,env=None):
        np.add.at(self.sampled,batch_inds,1)
        self.sample_total += len(batch_inds)
        self.sample_age_sum += int((self.total-self.inserted[batch_inds]).sum())
        return super()._get_samples(batch_inds,env)

    def audit(self,labels,cutoff):
        n = self.size()
        dates = self.dates[:n]
        real = dates[~self.synthetic[:n]]
        if len(real) and real.max()>cutoff:
            raise ValueError("Replay contains a session beyond the training cutoff")
        totals = Counter(labels[int(day)] for day in real)
        used = self.sampled[:n]
        real_unique = len(set(real.tolist()))
        return {"transitions":n,"real_dates":real_unique,"synthetic_transitions":int(self.synthetic[:n].sum()),
                "duplicate_real_fraction":1-real_unique/len(real) if len(real) else None,
                "portfolio_feature_std":self.observations[:n,0,40:].std(axis=0).tolist(),
                "unique_rounded_portfolio_states":len(np.unique(self.observations[:n,0,40:].round(3),axis=0)),
                "retained_age_quantiles":np.quantile(self.total-self.inserted[:n],[.1,.5,.9]).tolist(),
                "retained_sample_count_quantiles":np.quantile(used,[.1,.5,.9]).tolist(),
                "sampled_transitions_total":self.sample_total,
                "mean_age_at_sample":self.sample_age_sum/max(1,self.sample_total),
                "retained_never_sampled_fraction":float(np.mean(used==0)),
                "real_regime_counts":dict(totals),"time_limit_transitions":int(self.timeouts[:n].sum()),
                "allocated_buffer_bytes":sum(v.nbytes for v in vars(self).values() if isinstance(v,np.ndarray))}


def parameters(model):
    count = lambda net:sum(p.numel() for p in net.parameters())
    return {"total":count(model.actor)+count(model.critic),"actor":count(model.actor),"critic":count(model.critic),
            "critic_target":count(model.critic_target),"actor_target":count(model.actor_target) if hasattr(model,"actor_target") else 0}


def checkpoint(model, folder, budget):
    state = rng_snapshot(model)
    env = model.get_env().envs[0].unwrapped
    if isinstance(env,DiversityEnv):
        from portfoliorl.v7.training import EXPERIENCE_FIELDS
        state["diversity"] = {key:getattr(env,key) for key in EXPERIENCE_FIELDS}
    model.save(folder/f"{budget}.zip")
    with (folder/"continuation.tmp").open("wb") as stream:
        pickle.dump({"rng":state,"replay":model.replay_buffer,"noise":model.action_noise},stream,protocol=5)
    (folder/"continuation.tmp").replace(folder/f"{budget}.state")
    apply_snapshot(model,state)


def restore(family,folder,budget,env):
    model = ALGORITHMS[family].load(folder/f"{budget}.zip",env=env,device="cpu",force_reset=False)
    with (folder/f"{budget}.state").open("rb") as stream:
        state = pickle.load(stream)
    model.replay_buffer = state["replay"]
    model.replay_buffer.device = model.device
    model.action_noise = state["noise"]
    apply_snapshot(model,state["rng"])
    if "diversity" in state["rng"]:
        settings = state["rng"]["diversity"]
        env.activate(settings["path"])
        for key,value in settings.items():
            setattr(env,key,value)
    return model


def temperature(model):
    if not hasattr(model,"ent_coef_optimizer"):
        return None
    if model.ent_coef_optimizer is None:
        return model.ent_coef_tensor
    return model.log_ent_coef.detach().exp()


def qvalue(critic,obs,actions):
    values = critic(obs,actions)
    return torch.cat(values,dim=1) if isinstance(values,tuple) else values.flatten(start_dim=1)


@torch.no_grad()
def critic_probe(model):
    buffer = model.replay_buffer
    idx = np.linspace(0,buffer.size()-1,min(buffer.size(),512),dtype=int)
    o,a,n,r,d = (torch.as_tensor(x[idx,0]) for x in (buffer.observations,buffer.actions,
                                                  buffer.next_observations,buffer.rewards,buffer.dones))
    d = d*(1-torch.as_tensor(buffer.timeouts[idx,0]))
    q = qvalue(model.critic,o,a)
    t = temperature(model)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(485)
        if t is None:
            noise = torch.randn_like(a)*model.target_policy_noise
            act = (model.actor_target(n)+noise.clamp(-model.target_noise_clip,model.target_noise_clip)).clamp(-1,1)
            target = qvalue(model.critic_target,n,act).min(dim=1).values
            entropy = None
        else:
            act,logp = model.actor.action_log_prob(n)
            future = qvalue(model.critic_target,n,act)
            if isinstance(model,TQC):
                kept = future.shape[1]-model.critic.n_critics*model.top_quantiles_to_drop_per_net
                target = future.sort(dim=1).values[:,:kept].mean(dim=1)
            else:
                target = future.min(dim=1).values
            target = target-t*logp.flatten()
            entropy = float(-logp.mean())
    bellman = r+(1-d)*model.gamma*target
    estimate = q.mean(dim=1)
    tensors = [q,estimate,bellman,*model.policy.parameters()]
    if not all(torch.isfinite(v).all() for v in tensors):
        raise ValueError("Nonfinite weights or critic estimates")
    summary = lambda x:torch.quantile(x,torch.tensor([.05,.5,.95])).tolist()
    return {"entropy_temperature":float(t) if t is not None else None,"squashed_actor_entropy_mc":entropy,
            "q_mean":float(estimate.mean()),"q_quantiles":summary(q.flatten()),"target_quantiles":summary(bellman),
            "bellman_bias":float((estimate-bellman).mean()),"bellman_rmse":float((estimate-bellman).square().mean().sqrt())}


def cell(task):
    from portfoliorl.v7.environment import REGIMES, regimes
    clock,cpu = perf_counter(),process_time()
    root,name,cfg,seed,fold_id,budgets = task
    torch.set_num_threads(1)
    fold = fold_map()[fold_id]
    prepared = build(fold,"Control")
    if cfg.bootstrap:
        src,_ = paths(Path(root)/"data",fold_id,"original",60,False)
        env = DiversityEnv(src,prepared[1],Design(synthetic=.5,block=60))
    else:
        env = make_env(fold,"Control",prepared,training=True)
    folder = Path(root)/"runs"/name/f"seed{seed}-{fold_id}"
    folder.mkdir(parents=True,exist_ok=True)
    settings = folder/"settings.json"
    if settings.exists() and json.loads(settings.read_text())!=asdict(cfg):
        raise ValueError("Checkpoint configuration changed")
    if not settings.exists():
        write(settings,asdict(cfg))
    prior = max((int(p.stem) for p in folder.glob("*.state") if p.with_suffix(".json").exists()
                 and int(p.stem)<=max(budgets)),default=0)
    kind = ALGORITHMS[cfg.family]
    model = None
    labels = {int(day.strftime("%Y%m%d")):REGIMES[label] for day,label in zip(fold.train.index,regimes(fold.train))}
    rows = []
    for budget in budgets:
        path = folder/f"{budget}.json"
        if not path.exists():
            if model is None:
                model = restore(cfg.family,folder,prior,env) if prior else kind("MlpPolicy",env,seed=seed,device="cpu",**cfg.options())
            model.learn(budget-model.num_timesteps,reset_num_timesteps=False,log_interval=1)
            if model.num_timesteps!=budget:
                raise ValueError("Training budgets must align with train frequency")
            replay = model.replay_buffer
            stats = {k.removeprefix("train/"):float(v) for k,v in model.logger.name_to_value.items()
                     if k.startswith("train/") and np.isscalar(v)}
            if not all(np.isfinite(v) for v in stats.values()):
                raise ValueError("Nonfinite optimizer telemetry")
            real = {key:value for key,value in replay.visits.items() if key.startswith("real|")}
            synthetic = budget-sum(real.values())
            critic_steps = int(model._n_updates)
            actor_steps = critic_steps//model.policy_delay if cfg.family=="TD3" else critic_steps
            alpha_steps = critic_steps if getattr(model,"ent_coef_optimizer",None) is not None else 0
            training = {"decisions":budget,"gradient_updates":critic_steps+actor_steps+alpha_steps,
                        "critic_updates":critic_steps,"actor_updates":actor_steps,"temperature_updates":alpha_steps,
                        "updates_per_decision":critic_steps/budget,"unique_training_sessions":len(real),
                        "repeated_decisions":budget-synthetic-len(real),"synthetic_decisions":synthetic,
                        "session_visits":dict(replay.visits),"last_rollout":stats,
                        "exploration_action_counts":replay.training_intensity.tolist(),
                        "replay":replay.audit(labels,max(labels)),"critic":critic_probe(model)}
            statement = {"name":name,"seed":seed,"fold":fold_id,"budget":budget,"algorithm":cfg.family,
                         "parameters":parameters(model),"training":training,
                         "scores":scores(folder,str(budget),fold,"Control",prepared,model=model)}
            if budget==max(budgets):
                checkpoint(model,folder,budget)
            else:
                model.save(folder/f"{budget}.zip")
            write(path,statement)
            if budget==max(budgets):
                for state_path in folder.glob("*.state"):
                    if int(state_path.stem)!=budget:
                        state_path.unlink()
        rows.append(json.loads(path.read_text()))
    return rows,{"name":name,"seed":seed,"fold":fold_id,"budget":max(budgets),
                 "wall_seconds":perf_counter()-clock,"cpu_seconds":process_time()-cpu}

"""Deterministic financial replay, patience, and critic-return alignment."""
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from time import perf_counter,process_time

import numpy as np
import torch

from cryptorl.etf.data import write
from cryptorl.etf.evaluate import metrics, replay
from portfoliorl.v2.features import ObservationEnv
from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import build,make_env
from portfoliorl.v4.financial import matched
from portfoliorl.v4.search import EARLY,agg,selected_rows
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import MeasuredPPO
from portfoliorl.v5.timing import DELAYS,SHUFFLES,periodic_matched,prescribed,risk_matched,rows_from
from portfoliorl.v7.environment import REGIMES,regimes
from portfoliorl.v8.study import MID,OUTPUT,read
from portfoliorl.v8.training import ALGORITHMS,LONG,fold_map,qvalue,temperature


def observe(env,steps,model,family,labels):
    rewards = np.array([step["reward"] for step in steps])
    observations = []
    obs,_ = env.reset()
    for step in steps:
        observations.append(obs)
        obs,_,_,_,actual = env.step(step["action"])
        if abs(step["equity"]-actual["equity"])>1e-7:
            raise ValueError("Patience audit replay disagrees with financial accounting")
    actions = np.asarray([step["action"] for step in steps])
    fills = np.asarray([bool(step["trades"]) for step in steps])
    holds = actions[:,-1]<=0
    tensor,_ = model.policy.obs_to_tensor(np.asarray(observations))
    critic = None
    with torch.no_grad():
        if family=="PPO":
            raw = model.policy.get_distribution(tensor).distribution.mean
            expected = raw.clamp(-1,1)
        else:
            if family=="TD3":
                inputs = model.actor.extract_features(tensor,model.actor.features_extractor)
                raw = model.actor.mu[:-1](inputs)
            else:
                raw,_,_ = model.actor.get_action_dist_params(tensor)
            expected = raw.tanh()
            scaled = model.policy.scale_action(actions.astype(np.float32))
            value = qvalue(model.critic,tensor,torch.as_tensor(scaled)).mean(dim=1).numpy()
            discounted = np.zeros(len(rewards)+1)
            for i in range(len(rewards)-1,-1,-1):
                discounted[i] = rewards[i]+model.gamma*discounted[i+1]
            # Fixed 126-session reward-only horizon for each eligible decision; retain terminal tail separately.
            horizon = 126
            truncated = discounted[:-horizon]-model.gamma**horizon*discounted[horizon:]
            predictions = value[:len(truncated)]
            diff = predictions-truncated
            corr = np.corrcoef(predictions,truncated)[0,1] if predictions.std() and truncated.std() else None
            critic = {"gamma":model.gamma,"horizon":horizon,"observations":len(diff),
                      "q_mean":float(predictions.mean()),"realized_discounted_reward_mean":float(truncated.mean()),
                      "q_minus_realized_mean":float(diff.mean()),"q_minus_realized_rmse":float(np.sqrt(np.mean(diff**2))),
                      "correlation":float(corr) if corr is not None else None,
                      "entropy_temperature":float(temperature(model)) if temperature(model) is not None else None}
    np.testing.assert_allclose(actions,expected.numpy(),atol=1e-5,rtol=0)
    intensity = np.maximum(actions[:,-1],0.)
    state = np.array([labels[step["decision"]] for step in steps])
    patience = {"hold_fraction":float(holds.mean()),"no_fill_fraction":float((~fills).mean()),
                "positive_request_without_fill_fraction":float((~fills & ~holds).mean()),
                "longest_hold_streak":max((len(list(g)) for key,g in groupby(holds) if key),default=0),
                "consecutive_fill_fraction":float(np.mean(fills[1:]&fills[:-1])),
                "exact_lower_signal_saturation":float(np.mean(actions[:,-1]<=-1)),
                "exact_upper_signal_saturation":float(np.mean(actions[:,-1]>=1)),
                "near_abs_all_component_saturation":float(np.mean(np.abs(actions)>=.99)),
                "raw_signal_quantiles":np.quantile(raw.numpy()[:,-1],[.1,.5,.9]).tolist(),
                "intensity_quantiles":np.quantile(intensity,[.1,.5,.9]).tolist(),"regimes":{}}
    for label in REGIMES:
        mask = state==label
        if mask.any():
            patience["regimes"][label] = {"sessions":int(mask.sum()),"hold":float(holds[mask].mean()),
                                          "fills":float(fills[mask].mean()),
                                          "mean_intensity":float(intensity[mask].mean())}
    return patience,critic


def analyze(task):
    output,row,full = task
    cpu = process_time()
    torch.set_num_threads(1)
    family = row["algorithm"]
    source = V4 if family=="PPO" else output
    folder,data = rows_from(source,row)
    model = (MeasuredPPO if family=="PPO" else ALGORITHMS[family]).load(folder/f"{row['budget']}.zip",device="cpu")
    fold = fold_map()[row["fold"]]
    prepared = build(fold,"Control")
    features,norm,_ = prepared
    env = make_env(fold,"Control",prepared)
    labels = {str(day.date()):REGIMES[i] for day,i in zip(fold.history.index,regimes(fold.history))}
    values = data["replay"]
    patience,critic = observe(env,values,model,family,labels)
    train = ObservationEnv(fold.train,features.loc[fold.train.index],norm,groups=())
    result = {key:row[key] for key in ("name","budget","seed","fold","algorithm")}
    result.update(original=data["metrics"],in_sample=replay(train,model=model)["metrics"],
                  patience=patience,development_critic=critic)
    if full:
        sequence = [(row["target"],row["intensity"]) for row in values]
        check = prescribed(env,sequence)
        np.testing.assert_allclose([row["equity"] for row in check],[row["equity"] for row in values],atol=1e-8,rtol=0)
        timing = {"static exposure":matched(env,values),
                  "monthly exposure":periodic_matched(env,data["metrics"]),
                  "static risk matched":risk_matched(env,data["metrics"])}
        for lag in DELAYS:
            schedule = [([0.]*len(env.symbols)+[1.],0.)]*lag+sequence[:-lag]
            timing[f"delay {lag}"] = {"metrics":metrics(prescribed(env,schedule),env.symbols)}
        for seed in SHUFFLES:
            order = np.random.default_rng(seed).permutation(len(sequence))
            timing[f"shuffle {seed}"] = {"metrics":metrics(prescribed(env,[sequence[i] for i in order]),env.symbols)}
        result["timing"] = timing
    result["cpu_seconds"] = process_time()-cpu
    return result


def main(output=OUTPUT,workers=6):
    clock = perf_counter()
    rows = read(output/"results.json")["rows"]
    selected = read(output/"selection.json")
    confirmed = {"Control",*selected["confirmed"]}
    leaders = set()
    for family in ALGORITHMS:
        names = {row["name"] for row in rows if row["algorithm"]==family}
        groups = {name:selected_rows(rows,name,MID,EARLY,(42,)) for name in names}
        valid = [name for name,group in groups.items() if len(group)==len(EARLY)]
        if valid:
            leaders.add(max(valid,key=lambda name:(agg(groups[name]),name)))
    jobs = []
    for row in rows:
        name,seed,budget = (row[k] for k in ("name","seed","budget"))
        full = name in confirmed and seed in SEEDS and budget in (MID,LONG) or name in leaders and seed==42 and budget==MID
        if full or budget==MID and seed==42:
            jobs.append((output,row,full))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(analyze,jobs))
    write(output/"diagnostics.json",result)
    write(output/"diagnostic-runtime.json",{"wall_seconds":perf_counter()-clock,
                                           "cpu_seconds":sum(row["cpu_seconds"] for row in result)})
    print("Diagnosed",len(result),"checkpoints",flush=True)


if __name__=="__main__":
    main()

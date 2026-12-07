"""Real historical diagnostics for finalist allocation timing and generalization."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter, process_time

import numpy as np
import torch

from cryptorl.etf.data import write
from cryptorl.etf.env import INITIAL
from cryptorl.etf.evaluate import metrics, replay
from portfoliorl.v2.features import ObservationEnv
from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import make_env
from portfoliorl.v4.search import EARLY, agg, selected_rows
from portfoliorl.v4.financial import matched
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import MeasuredPPO
from portfoliorl.v5.timing import DELAYS, SHUFFLES, periodic_matched, prescribed, risk_matched, rows_from
from portfoliorl.v7.environment import TEMPLATES
from portfoliorl.v7.study import MID, OUTPUT, read
from portfoliorl.v7.training import BUDGETS, LONG, fold_map, paths


class InitialStateReplay(ObservationEnv):
    def reset(self, **kwargs):
        super().reset(**kwargs)
        self.cash = INITIAL*self.initial_weights[-1]
        self.basis = INITIAL*self.initial_weights[:-1]
        self.shares = self.basis/self.closes[self.i]
        return self.observation(), {}


def diagnose(job):
    output,row,history,full,initial = job
    cpu = process_time()
    torch.set_num_threads(1)
    fold = fold_map()[row["fold"]]
    sources,prepared = paths(output/"data",row["fold"],history,0,False)
    data_root = V4 if row.get("source")=="v4" else output
    folder,data = rows_from(data_root,row)
    model = MeasuredPPO.load(folder/f"{row['budget']}.zip",device="cpu")
    norm = prepared[1]
    train = ObservationEnv(fold.train,prepared[0].loc[fold.train.index],norm,groups=())
    in_sample = replay(train,model=model)["metrics"]
    result = {key:row[key] for key in ("name","fold","seed","budget")}
    result.update(original=data["metrics"],in_sample=in_sample)
    if history=="expanded":
        frame,features = sources["original"]
        extended = ObservationEnv(frame,features,norm,groups=())
        result["extended_in_sample"] = replay(extended,model=model)["metrics"]
    if full:
        env = make_env(fold,"Control",prepared)
        actual = data["metrics"]
        values = data["replay"]
        decisions = [(step["target"],step["intensity"]) for step in values]
        check = prescribed(env,decisions)
        np.testing.assert_allclose([x["equity"] for x in check],[x["equity"] for x in values],rtol=0,atol=1e-8)
        timing = {"static exposure":matched(env,values),"monthly exposure":periodic_matched(env,actual),
                  "static risk matched":risk_matched(env,actual)}
        for lag in DELAYS:
            neutral = [0.]*len(env.symbols)+[1.]
            schedule = [(neutral,0.)]*lag+decisions[:-lag]
            timing[f"delay {lag}"] = {"metrics":metrics(prescribed(env,schedule),env.symbols)}
        for seed in SHUFFLES:
            order = np.random.default_rng(seed).permutation(len(decisions))
            timing[f"shuffle {seed}"] = {"metrics":metrics(prescribed(env,[decisions[i] for i in order]),env.symbols)}
        result["timing"] = timing
    if initial:
        env = InitialStateReplay(fold.history,prepared[0],norm,groups=(),start=fold.evaluation[0])
        result["initial_states"] = {}
        for name,weights in zip(("equal","equity-heavy","bond-heavy","mixed"),TEMPLATES[1:]):
            env.initial_weights = weights
            result["initial_states"][name] = replay(env,model=model)["metrics"]
    result["cpu_seconds"] = process_time()-cpu
    return result


def run(output=OUTPUT,workers=6):
    clock = perf_counter()
    state = read(output/"results.json")
    select = read(output/"selection.json")
    confirmed = {"Control",*select["confirmed"]}
    early_groups = {name:selected_rows(state["rows"],name,MID,EARLY,(42,))
                    for name in {row["name"] for row in state["rows"]}-confirmed}
    scouting = {"Extended",*sorted((name for name,group in early_groups.items() if len(group)==2),
                                   key=lambda name:(-agg(early_groups[name]),name))[:2]}
    jobs = []
    for row in state["rows"]:
        name,seed,budget = (row[key] for key in ("name","seed","budget"))
        full = seed in SEEDS and name in confirmed and (budget==MID or
                 budget==LONG and (name=="Control" or name in select["extended"]))
        full = full or seed==42 and budget==MID and name in scouting
        initial = budget==MID and seed==42 and name in {"Control","InitialTemplates","InitialDirichlet"}
        if full or initial or name in confirmed and seed in SEEDS and budget in BUDGETS:
            history = "expanded" if name.startswith("Extended") and row.get("source")!="v4" else "original"
            jobs.append((output,row,history,full,initial))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(diagnose,jobs))
    write(output/"diagnostics.json",result)
    write(output/"diagnostic-runtime.json",{"wall_seconds":perf_counter()-clock,
                                           "cpu_seconds":sum(row["cpu_seconds"] for row in result)})
    print("Analyzed",len(result),"checkpoints",flush=True)


if __name__ == "__main__":
    run()

"""Development selection and a separately sealed reserved ETF evaluation."""

import gzip
import json
from pathlib import Path
from shutil import copy2
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from cryptorl.etf.data import frozen_feature_digest, digest, load, write
from cryptorl.etf.env import PortfolioEnv, STANDARD, fit
from cryptorl.etf.evaluate import BENCHMARKS, replay

SEEDS = (42, 123, 456)
BUDGETS = (25000, 50000, 100000, 250000)
PPO_OPTIONS = dict(n_steps=512, batch_size=128, n_epochs=10, gamma=.995, gae_lambda=.95,
                   learning_rate=.0003, ent_coef=.005, clip_range=.2)
CRITERIA = {"min_positive_seeds": 2, "max_drawdown": .30, "max_cost_to_initial": .05,
            "min_active_seeds": 2, "min_rebalances": 8, "min_weight_std": .05,
            "required_benchmark": "Monthly equal weight", "required_cagr_gap": -.02,
            "max_benchmark_drawdown_excess": .05,
            "positive_double_cost_average": True}
COSTS = (0, 1, 2)
EVALUATION_WARMUP = 200


class Learning(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rollouts, self.steps = [], []

    def _on_step(self):
        self.steps.extend(self.locals["infos"])
        return True

    def _on_rollout_end(self):
        self.rollouts.append({
            "decisions": self.num_timesteps,
            "advantage_p10_p50_p90": np.quantile(self.model.rollout_buffer.advantages, [.1,.5,.9]).tolist(),
            **self.optimizer(),
        })

    def optimizer(self):
        return {key.removeprefix("train/"): float(value)
                for key, value in self.model.logger.name_to_value.items()
                if key.startswith("train/") and np.isscalar(value)}


def calibration(train, normalizer):
    env = PortfolioEnv(train, normalizer, episode=252)
    rng = np.random.default_rng(752)
    rows = []
    for seed in SEEDS:
        env.reset(seed=seed)
        for _ in range(252):
            _, _, _, _, info = env.step(rng.uniform(-1, 1, env.action_space.shape))
            rows.append(info)
    distributions = {field: np.quantile([abs(row[field]) for row in rows if row[field] != 0],
                                         [.1,.5,.9]).tolist()
                     for field in ("base", "turnover", "drawdown_increment")}
    typical = distributions["base"][1]
    turnover = .15*typical/distributions["turnover"][1]
    drawdown = .15*typical/distributions["drawdown_increment"][1]
    return {"distributions": distributions, "decisions": len(rows)}, {
        "A": [0., 0.], "B": [turnover, 0.], "C": [turnover, drawdown],
    }


def evaluate(frame, norm, directory, label, *, model=None, name=None):
    results = {}
    for cost in COSTS:
        start = frame.index[EVALUATION_WARMUP]
        env = PortfolioEnv(frame, norm, start=start, cost=cost)
        data = replay(env, model=model, name=name)
        path = directory / f"{label}-{cost}.json.gz"
        with gzip.open(path, "wt", compresslevel=3) as stream:
            json.dump(data, stream, allow_nan=False, separators=(",", ":"))
        results[str(cost)] = data["metrics"]
    return results


def ranking(rows):
    standard = [row["scores"]["1"] for row in rows]
    sharpe = np.mean([x["sharpe"] if x["sharpe"] is not None else 0. for x in standard])
    cagr = np.mean([x["cagr"] for x in standard])
    dd = np.mean([x["max_drawdown"] for x in standard])
    return float(sharpe+.5*cagr-.25*dd)


def develop(root, max_budget=100000):
    torch.set_num_threads(1)
    destination = root / "development"
    destination.mkdir(exist_ok=True)
    if (root / "freeze.json").exists():
        raise ValueError("Development is closed for this frozen research directory")
    train, dev = load(root, "train"), load(root, "development")
    norm = fit(train)
    history = pd.concat([train.tail(EVALUATION_WARMUP), dev])
    audit, configs = calibration(train, norm)
    protocol = {"normalizer": norm, "calibration": audit, "configurations": configs, "seeds": list(SEEDS),
                "ppo": PPO_OPTIONS, "development_years": [2019, 2020, 2021], "budget_ceiling": max_budget,
                "costs": list(STANDARD), "criteria": CRITERIA, "selection": "mean Sharpe + .5 mean CAGR - .25 mean max drawdown"}
    registered = destination / "design.json"
    if registered.exists() and json.loads(registered.read_text()) != protocol:
        raise ValueError("Existing development design differs")
    write(registered, protocol)
    print("Development plan", json.dumps({**protocol, "normalizer": norm["last_fit"]}), flush=True)
    results_path = destination / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {"benchmarks": {}, "runs": []}
    symbols = train.columns.get_level_values(0)
    requires = {"SPY buy and hold": {"SPY"}, "QQQ buy and hold": {"QQQ"}, "Monthly 60-40": {"SPY", "TLT"}}
    for name in BENCHMARKS:
        if name not in results["benchmarks"] and requires.get(name, set()).issubset(symbols):
            results["benchmarks"][name] = evaluate(history, norm, destination, name, name=name)
    write(results_path, results)

    def run(config, budget, coefficients, previous=None):
        cohort = []
        for seed in SEEDS:
            label = f"{config}-{seed}-{budget}"
            saved = next((row for row in results["runs"] if row["label"] == label), None)
            if saved is not None:
                cohort.append(saved)
                continue
            env = PortfolioEnv(train, norm, episode=252, reward=coefficients)
            model = (PPO.load(destination / f"{config}-{seed}-{previous}.zip", env=env, device="cpu")
                     if previous else PPO("MlpPolicy", env, seed=seed, device="cpu", **PPO_OPTIONS,
                                          policy_kwargs={"net_arch": {"pi": [64,64], "vf": [64,64]}}))
            callback = Learning()
            start = perf_counter()
            model.learn(budget-model.num_timesteps, reset_num_timesteps=False, callback=callback)
            seconds = perf_counter()-start
            model.save(destination / f"{label}.zip")
            scores = evaluate(history, norm, destination, label, model=model)
            detail = {"optimizer": callback.optimizer(), "rollouts": callback.rollouts,
                      "training_quantiles": {key: np.quantile([i[key] for i in callback.steps], [.1,.5,.9]).tolist()
                                             for key in ("base","reward","turnover","turnover_penalty",
                                                         "drawdown_penalty","relative_penalty","intensity")}}
            write(destination / f"{label}-learning.json", detail)
            saved = dict(label=label, config=config, seed=seed, budget=budget, decisions=model.num_timesteps,
                         parameters=sum(p.numel() for p in model.policy.parameters()), reward=coefficients,
                         seconds=seconds, scores=scores)
            results["runs"].append(saved)
            cohort.append(saved)
            write(results_path, results)
            print(label, model.num_timesteps, f"{seconds:.1f}s", f"net {scores['1']['net_return']:.2%}", flush=True)
        return cohort

    groups = {(name,25000): run(name,25000,coefficients) for name,coefficients in configs.items()}
    passive = results["benchmarks"][CRITERIA["required_benchmark"]]
    if max(ranking(group) for group in groups.values()) < ranking([{"scores": passive}]):
        best_start = max(groups, key=lambda key: ranking(groups[key]))[0]
        configs["R"] = [*configs[best_start], .25]
        write(destination / "relative-design.json", {"parent_reward": best_start, "reward": configs["R"]})
        groups["R",25000] = run("R",25000,configs["R"])
    top = sorted(groups, key=lambda key: ranking(groups[key]), reverse=True)[:2]
    if max_budget >= 50000:
        for name, _ in top:
            groups[name,50000] = run(name,50000,configs[name],25000)
    selected = max(groups, key=lambda key: ranking(groups[key]))
    # Progress one cohort only if the 50k checkpoint improved its own development score.
    name, budget = selected
    for target in (100000,250000):
        if max_budget < target or budget != BUDGETS[BUDGETS.index(target)-1]:
            break
        previous = BUDGETS[BUDGETS.index(budget)-1]
        if ranking(groups[name,budget]) <= ranking(groups[name,previous]):
            break
        groups[name,target] = run(name,target,configs[name],budget)
        if ranking(groups[name,target]) <= ranking(groups[name,budget]):
            break
        budget = target
    selected = max(groups, key=lambda key: ranking(groups[key]))
    ranking_rows = [{"config": key[0], "budget": key[1], "score": ranking(rows)}
                    for key, rows in sorted(groups.items())]
    write(destination / "selection.json", {"selected": list(selected), "groups": ranking_rows,
                                            "models": [row["label"] for row in groups[selected]]})
    return selected


def freeze(root):
    path = root / "freeze.json"
    if path.exists():
        return json.loads(path.read_text())
    folder = root / "frozen"
    folder.mkdir(exist_ok=True)
    development = root / "development"
    selection = json.loads((development / "selection.json").read_text())
    design = json.loads((development / "design.json").read_text())
    results = json.loads((development / "results.json").read_text())
    files = {}
    for name in selection["models"]:
        filename = f"{name}.zip"
        copy2(development / filename, folder / filename)
        files[filename] = digest(folder / filename)
    chosen = {row["label"]: row["reward"] for row in results["runs"] if row["label"] in selection["models"]}
    specifications = json.loads((root / "dataset.json").read_text())
    manifest = {"checkpoint_digests": files, "universe": specifications["universe"],
                "feature_processor_digest": frozen_feature_digest(), "normalizer": design["normalizer"], "selection": selection,
                "reward": chosen, "dataset_digest": digest(root / "dataset.json"), "criteria": CRITERIA,
                "benchmarks": list(results["benchmarks"]), "cost": list(STANDARD), "start": "2022-01-03", "end": "2025-12-31",
                "code": {name: digest(Path(__file__).with_name(name)) for name in
                         ("env.py", "data.py", "evaluate.py", "experiment.py")}}
    write(path, manifest)
    (root / "freeze.sha256").write_text(digest(path)+"\n")
    return manifest


def final(root):
    torch.set_num_threads(1)
    path = root / "freeze.json"
    if not path.exists() or (root / "freeze.sha256").read_text().strip() != digest(path):
        raise ValueError("Seal ETF checkpoints and evaluation criteria first")
    sealed = json.loads(path.read_text())
    if (digest(root / "dataset.json") != sealed["dataset_digest"]
        or frozen_feature_digest() != sealed["feature_processor_digest"]
        or any(digest(Path(__file__).with_name(name)) != checksum for name, checksum in sealed["code"].items())
        or any(digest(root / "frozen" / name) != checksum for name,checksum in sealed["checkpoint_digests"].items())):
        raise ValueError("Frozen ETF protocol or artifacts changed")
    output = root / "final"
    output.mkdir(exist_ok=True)
    published = output / "results.json"
    if published.exists():
        raise ValueError("Reserved evaluation already published")
    dev = load(root,"development")
    test = load(root,"test",frozen=True)
    history = pd.concat([dev.tail(EVALUATION_WARMUP),test])
    results = {"benchmarks": {}, "models": {}, "criteria": sealed["criteria"]}
    for name in sealed["benchmarks"]:
        results["benchmarks"][name] = evaluate(history, sealed["normalizer"], output, name, name=name)
    for name in sealed["selection"]["models"]:
        model = PPO.load(root / "frozen" / f"{name}.zip", device="cpu")
        results["models"][name] = evaluate(history, sealed["normalizer"], output, name, model=model)
    model_scores = [row["1"] for row in results["models"].values()]
    benchmark_score = results["benchmarks"][sealed["criteria"]["required_benchmark"]]["1"]
    active_seeds = 0
    for name in results["models"]:
        with gzip.open(output / f"{name}-1.json.gz", "rt") as stream:
            rows = json.load(stream)["replay"]
        weights = np.asarray([row["weights"] for row in rows])
        rebalances = results["models"][name]["1"]["rebalances"]
        active_seeds += int(weights.std(axis=0).max() >= CRITERIA["min_weight_std"]
                            and rebalances >= CRITERIA["min_rebalances"])
    checks = {
        "positive_return": sum(row["net_return"] > 0 for row in model_scores) >= CRITERIA["min_positive_seeds"]
                           and np.mean([row["net_return"] for row in model_scores]) > 0,
        "risk_adjusted": np.mean([row["sharpe"] or 0 for row in model_scores]) >= benchmark_score["sharpe"]
                         and np.mean([row["cagr"] for row in model_scores]) >= benchmark_score["cagr"] + CRITERIA["required_cagr_gap"],
        "drawdown": max(row["max_drawdown"] for row in model_scores) <= CRITERIA["max_drawdown"]
                    and np.mean([row["max_drawdown"] for row in model_scores]) <= benchmark_score["max_drawdown"] + CRITERIA["max_benchmark_drawdown_excess"],
        "cost": np.mean([row["costs"]/row["starting_equity"] for row in model_scores]) <= CRITERIA["max_cost_to_initial"],
        "dynamic": active_seeds >= CRITERIA["min_active_seeds"],
        "double_cost": np.mean([row["2"]["net_return"] for row in results["models"].values()]) > 0,
    }
    results["success"] = {name: bool(value) for name,value in checks.items()}
    results["passed_all"] = all(results["success"].values())
    write(published, results)
    return results

"""Phase 12B staged reward screening on strictly pre-test Coinbase data."""

from collections import Counter
from dataclasses import asdict
import gzip
import json
from math import log
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from cryptorl.inference import frozen_models
from cryptorl.v7.data import BAR, folds, load
from cryptorl.v7.environment import Reward, TradingV7, fit
from cryptorl.v7.evaluate import benchmark, frozen_v4, hourly_windows, policy, quantiles, replay

CENTERS = Reward(.041585, .005147, 15.2853, .15)
BUDGETS = (25000, 100000, 300000, 1216512)
PPO_SETTINGS = dict(n_steps=512, batch_size=128, n_epochs=10, gamma=.995,
                    gae_lambda=.99, ent_coef=.01, learning_rate=.0003)
PEERS = ("cash", "buy_hold", "fixed25", "fixed50", "fixed75", "sma", "rsi", "random5")
EPISODE = 864


def write_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def isolated():
    return {"Control": Reward(), **{
        f"{label}{scale:g}": Reward(**{component: getattr(CENTERS, component) * scale})
        for label, component in (("T", "turnover"), ("F", "frequency"))
        for scale in (.5, 1, 2, 4)
    }}


def reward_audit(parts, rewards, increments, turnover):
    return {"components": {key: quantiles([row[key] for row in parts]) for key in asdict(CENTERS)},
            "base": quantiles([row["base"] for row in parts]),
            "positive": quantiles([row["base"] for row in parts if row["base"] > 0]),
            "negative": quantiles([row["base"] for row in parts if row["base"] < 0]),
            "drawdown_increments": quantiles([value for value in increments if value > 0]),
            "executed_turnover": quantiles([value for value in turnover if value > 0]),
            "total": quantiles(rewards),
            "absolute_base_sum": sum(abs(row["base"]) for row in parts),
            "penalty_sums": {key: sum(row[key] for row in parts) for key in asdict(CENTERS)}}


class Diagnostics(BaseCallback):
    def __init__(self, entropy_decay=False):
        super().__init__()
        self.entropy_decay = entropy_decay
        self.parts, self.rewards, self.increments, self.turnover = [], [], [], []
        self.actions = Counter()
        self.rollouts = []

    def _on_step(self):
        for info in self.locals["infos"]:
            self.parts.append(info["reward_parts"])
            self.rewards.append(info["reward"])
            self.increments.append(info["drawdown_increment"])
            self.turnover.append(info["turnover"])
            self.actions[info["action"]] += 1
        return True

    def _on_rollout_start(self):
        if self.entropy_decay:
            progress = min(1., self.num_timesteps / BUDGETS[0])
            self.model.ent_coef = .01 + (.001 - .01) * progress

    def _on_rollout_end(self):
        self.rollouts.append({"completed_decisions": self.model.num_timesteps,
                              "advantage": quantiles(self.model.rollout_buffer.advantages.ravel()),
                              "entropy_coefficient": self.model.ent_coef,
                              **self.optimizer_metrics()})

    def optimizer_metrics(self):
        logger = self.model.logger.name_to_value
        return {name: float(logger["train/" + name]) for name in
                ("policy_gradient_loss", "value_loss", "approx_kl", "explained_variance", "clip_fraction")
                if "train/" + name in logger} | (
            {"entropy": float(-logger["train/entropy_loss"])} if "train/entropy_loss" in logger else {}
        )

    def report(self):
        return {"reward": reward_audit(self.parts, self.rewards, self.increments, self.turnover),
                "actions": dict(self.actions), "rollouts": self.rollouts,
                "final_optimizer": self.optimizer_metrics()}


class CadenceControl(gym.Wrapper):
    """Separate twelve-hour policy with the same five-minute marks and costs."""

    interval = 144

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info

    def step(self, action):
        total = 0.
        for offset in range(self.interval):
            obs, reward, terminated, truncated, info = self.env.step(action if offset == 0 else 0)
            total += reward
        obs[-1] = action
        return obs, total, terminated, truncated, info

    @staticmethod
    def alignment(env):
        boundaries = env.times.iloc[env.starts] + BAR
        return env.starts[(boundaries.dt.minute.eq(0) & boundaries.dt.hour.mod(12).eq(0)).to_numpy()]


def cadence_policy(model):
    choose = policy(model)
    last = 0

    def act(env, obs, step):
        nonlocal last
        if step % CadenceControl.interval:
            return 0, None, 0.
        obs[-1] = last
        last, probabilities, fraction = choose(env, obs, step)
        return last, probabilities, fraction

    return act


def train_cadence(env, seed, budget, path):
    if path.is_file():
        return PPO.load(path, device="cpu")
    prior_starts, prior_reward = env.starts, env.reward_model
    env.starts, env.reward_model = CadenceControl.alignment(env), Reward()
    try:
        model = PPO("MlpPolicy", CadenceControl(env), seed=seed, device="cpu", n_steps=16, batch_size=16,
                    n_epochs=PPO_SETTINGS["n_epochs"], gamma=PPO_SETTINGS["gamma"]**CadenceControl.interval,
                    gae_lambda=PPO_SETTINGS["gae_lambda"]**CadenceControl.interval,
                    learning_rate=PPO_SETTINGS["learning_rate"], ent_coef=PPO_SETTINGS["ent_coef"])
        model.learn((budget + CadenceControl.interval - 1) // CadenceControl.interval)
        model.save(path)
        print(path.stem, model.num_timesteps, "twelve-hour decisions", flush=True)
        return model
    finally:
        env.starts, env.reward_model = prior_starts, prior_reward


def prepare(frame, summary):
    start = pd.Timestamp(summary["start"])
    end = pd.Timestamp(summary["end_exclusive"])
    if end - start < pd.Timedelta(days=730):
        raise ValueError("Phase 12B screening requires at least two years of research coverage")
    confirmation = end - pd.Timedelta(days=60)
    development = frame[frame.timestamp.lt(confirmation)]
    for train, validation, split in folds(development, start, confirmation):
        normalizer = fit(train)
        yield train, validation, normalizer, split


def episode_starts(env, windows):
    starts = [int(index) for index in env.starts
              if env.times.iat[index].minute == 55 and (env.times.iat[index].hour + 1) % 12 == 0
              and all(env.times.iat[index] + BAR * (1 + j) in windows for j in range(0, EPISODE, 144))]
    # Three chronological, nonoverlapping slices around fixed validation quantiles.
    chosen = [starts[int((len(starts)-1)*fraction)] for fraction in (.15, .50, .85)] if starts else []
    if len(chosen) != 3 or min(np.diff(chosen)) < EPISODE:
        raise ValueError("Need three disjoint warmed episodes per validation fold")
    return chosen


def design_row(rows):
    scores = [row["scores"]["V7-" + row["variant"]] for row in rows if row["cost"] == 1]
    peers = [row["scores"]["exposure_match"]["net_return"] for row in rows if row["cost"] == 1]
    returns = [s["net_return"] for s in scores]
    strata = {}
    for key in ("fold", "seed"):
        groups = {}
        for row, value in zip((row for row in rows if row["cost"] == 1), returns):
            groups.setdefault(row[key], []).append(value)
        strata[key] = {str(group): float(np.mean(values)) for group, values in groups.items()}
    return {
        "mean_return": float(np.mean(returns)), "worst_drawdown": max(s["max_drawdown"] for s in scores),
        "median_turnover": float(np.median([s["turnover"] for s in scores])),
        "mean_exposure_relative_return": float(np.mean(np.asarray(returns) - peers)),
        "positive_episodes": sum(ret > 0 for ret in returns), "episodes": len(returns),
        "flagged_episodes": sum(bool(s["degeneracy"]) for s in scores),
        "fold_returns": strata["fold"], "seed_returns": strata["seed"],
    }


def rank(rows):
    return (-rows["mean_return"], rows["worst_drawdown"], rows["median_turnover"])


def qualifies(stats, control):
    return (stats["mean_return"] > max(0., control["mean_return"])
            and stats["mean_exposure_relative_return"] > 0
            and stats["positive_episodes"] * 2 > stats["episodes"]
            and sum(value > 0 for value in stats["fold_returns"].values()) * 2 > len(stats["fold_returns"])
            and sum(value > 0 for value in stats["seed_returns"].values()) * 2 > len(stats["seed_returns"])
            and stats["worst_drawdown"] <= control["worst_drawdown"]
            and stats["median_turnover"] < control["median_turnover"]
            and stats["flagged_episodes"] == 0)


def screen_phase(directory, budget, seeds):
    if budget not in BUDGETS or len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Use a registered budget and distinct seeds")
    torch.set_num_threads(1)
    frame, summary = load(directory)
    print("Dataset quality:", json.dumps(summary), flush=True)
    root = directory / "screening"
    root.mkdir(exist_ok=True)
    protocol, models = frozen_models()
    _, v4, v4_normalizer = models["V4-42"]
    v4_fit_end = protocol.get("partitions", {}).get("validation", {}).get("end_utc_exclusive")
    if v4_fit_end is None:
        from cryptorl.v7.data import cutoff
        v4_fit_end = cutoff().isoformat()
    prepared = []
    for train, validation, norm, split in prepare(frame, summary):
        history = pd.concat([train.tail(12000), validation])
        windows = hourly_windows(history, v4_normalizer)
        train_env = TradingV7(train, norm, training=True, steps=EPISODE)
        evaluations = {cost: TradingV7(validation, norm, steps=EPISODE, costs=cost) for cost in (0, 1, 2)}
        starts = episode_starts(evaluations[1], windows)
        timings = [(evaluations[1].times.iat[index]+BAR).isoformat() for index in starts]
        prepared.append((train_env, evaluations, windows, starts, {
            **split, "train_rows": len(train), "validation_rows": len(validation),
            "normalizer": norm, "episodes": timings,
        }))
    design = {
        "dataset": summary, "episode_steps": EPISODE, "v4_refit_end_exclusive": v4_fit_end, "folds": [row[-1] for row in prepared],
        "confirmation_start": (pd.Timestamp(summary["end_exclusive"])-pd.Timedelta(days=60)).isoformat(),
        "confirmation_end_exclusive": summary["end_exclusive"], "ppo": PPO_SETTINGS,
        "budgets": list(BUDGETS), "initial_seeds": seeds if budget == 25000 else None,
        "e_folding_hours": {"discount": -1/12/log(PPO_SETTINGS["gamma"]),
                           "gae": -1/12/log(PPO_SETTINGS["gamma"]*PPO_SETTINGS["gae_lambda"])},
        "stage_selection": "Mean net return, worst drawdown, median turnover. Test the top two levels from each isolated family in pairs. Add downside variants to the best execution-shaped row.",
        "cadence_control": {"interval_bars": CadenceControl.interval, "rollout": 16, "batch_size": 16},
        "entropy_ablation": {"baseline": .01, "fixed_low": .001, "decay_from": .01, "decay_to": .001},
        "promotion": "Positive mean above cash and Control, above exposure match on mean, majority positive episodes, folds and seeds, worst drawdown no higher than Control, median turnover lower than Control, no flagged episode.",
    }
    design_path = root / "design.json"
    if design_path.exists():
        registered = json.loads(design_path.read_text())
        if budget != 25000:
            design["initial_seeds"] = registered["initial_seeds"]
        if registered != design:
            raise ValueError("Existing design differs from this invocation")
    elif budget != 25000:
        raise ValueError("Complete the 25,000-decision screen first")
    else:
        write_json(design_path, design)

    output = root / str(budget)
    output.mkdir(exist_ok=True)
    results_path = output / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    protocol_path = output / "seeds.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != seeds:
        raise ValueError("Resume with the same seed list")
    write_json(protocol_path, seeds)

    def run(stage, configurations):
        config = {name: asdict(reward) for name, reward in configurations.items()}
        write_json(output / f"{stage}.json", config)
        print(stage, json.dumps(config), flush=True)
        for name, reward in configurations.items():
            for fold, (env, evaluations, windows, starts, _) in enumerate(prepared, 1):
                for seed in seeds:
                    key = f"{name}-fold{fold}-seed{seed}"
                    if any(result["run"] == key for result in results):
                        continue
                    env.reward_model = reward
                    previous = [root / str(value) / f"{key}.zip" for value in BUDGETS if value < budget]
                    checkpoint = next((path for path in reversed(previous) if path.is_file()), None)
                    model = PPO.load(checkpoint, env=env, device="cpu") if checkpoint else PPO(
                        "MlpPolicy", env, seed=seed, device="cpu", **PPO_SETTINGS)
                    model.set_random_seed(seed)
                    if name.endswith("-entropy-low"):
                        model.ent_coef = .001
                    callback = Diagnostics(entropy_decay=name.endswith("-entropy-decay"))
                    clock = perf_counter()
                    if model.num_timesteps < budget:
                        model.learn(budget-model.num_timesteps, reset_num_timesteps=False, callback=callback)
                    seconds = perf_counter()-clock
                    model.save(output / f"{key}.zip")
                    cadence = None
                    if name == "Control":
                        cadence = train_cadence(env, seed, budget, output / f"cadence12h-fold{fold}-seed{seed}.zip")
                    for cost, evaluation in evaluations.items():
                        evaluation.reward_model = reward
                        for episode, index in enumerate(starts, 1):
                            actor = replay(evaluation, policy(model), index)
                            paths = {"V7-" + name: actor}
                            peers = ("frequency_match", "exposure_match")
                            if name == "Control":
                                peers += PEERS
                                paths["frozen_v4_seed42"] = replay(evaluation, frozen_v4(v4, windows), index)
                                paths["coinbase_12h_control"] = replay(evaluation, cadence_policy(cadence), index)
                            paths.update({peer: replay(evaluation, benchmark(peer, seed, actor), index) for peer in peers})
                            archive = f"{key}-episode{episode}-cost{cost}.json.gz"
                            with gzip.open(output / archive, "wt") as stream:
                                json.dump(paths, stream, separators=(",", ":"), allow_nan=False)
                            results.append({"run": key, "variant": name, "fold": fold, "seed": seed,
                                            "episode": episode, "cost": cost, "archive": archive,
                                            "completed_decisions": model.num_timesteps, "seconds": seconds,
                                            "scores": {label: value["metrics"] for label, value in paths.items()}})
                    write_json(output / f"{key}-learning.json", callback.report())
                    write_json(results_path, results)
                    print(key, model.num_timesteps, f"{seconds:.1f}s PPO", flush=True)
        return {name: design_row([row for row in results if row["variant"] == name]) for name in configurations}

    if budget == 25000:
        initial = isolated()
        stats = run("isolated", initial)
        top_t = sorted((key for key in initial if key.startswith("T")), key=lambda key: rank(stats[key]))[:2]
        top_f = sorted((key for key in initial if key.startswith("F")), key=lambda key: rank(stats[key]))[:2]
        pairs = {t + f: Reward(initial[t].turnover, initial[f].frequency) for t in top_t for f in top_f}
        stats.update(run("paired", pairs))
        execution = initial | pairs
        best = min((key for key in execution if key != "Control"), key=lambda key: rank(stats[key]))
        base = execution[best]
        downside = {best + label: Reward(base.turnover, base.frequency, drawdown, loss)
                    for label, drawdown, loss in (("-D", CENTERS.drawdown, 0), ("-L", 0, CENTERS.loss),
                                                  ("-DL", CENTERS.drawdown, CENTERS.loss))}
        stats.update(run("downside", downside))
        configurations = execution | downside
        entropy = {best + "-entropy-low": base, best + "-entropy-decay": base}
        entropy_stats = run("entropy", entropy)
        write_json(output / "entropy-comparison.json",
                   {"baseline": best, "scores": {best: stats[best], **entropy_stats}})
    else:
        previous_budget = BUDGETS[BUDGETS.index(budget)-1]
        prior = json.loads((root / str(previous_budget) / "summary.json").read_text())
        if not prior["promoted"]:
            raise ValueError("No configuration met the registered promotion criteria")
        if len(seeds) < 2:
            raise ValueError("Extended training requires at least two seeds")
        configurations = {"Control": Reward()} | {
            key: Reward(**prior["configurations"][key]) for key in prior["promoted"]
        }
        stats = run("extended", configurations)
    promoted = [key for key in sorted(stats, key=lambda key: rank(stats[key]))
                if key != "Control" and qualifies(stats[key], stats["Control"])]
    write_json(output / "summary.json", {"scores": stats, "promoted": promoted,
                                         "configurations": {key: asdict(value) for key, value in configurations.items()}})

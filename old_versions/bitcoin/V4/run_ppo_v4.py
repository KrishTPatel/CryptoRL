"""Execute the preregistered Phase 8 walk-forward PPO research protocol."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import itertools
import json
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_validation_partition
from old_versions.bitcoin.shared.feature_processor import DEFAULT_PARAMETERS, FeatureProcessor
from old_versions.bitcoin.shared.phase8_folds import FOLDS, prepare_folds
from old_versions.bitcoin.shared.phase8_metrics import metrics, policy_episode
from old_versions.bitcoin.V1.run_ppo_experiments import SEEDS
from old_versions.bitcoin.V4.trading_env_v4 import INTERVALS, CryptoTradingEnvV4
from old_versions.bitcoin.V1.train_ppo import PPOConfig, _write_json, train


ROOT = Path("models/ppo_v4/phase8")
COEFFICIENTS = (0., .1, .25, .5, 1., 2.)
GAMMAS = (.99, .995, .999)
ENTROPIES = (.01, 0., .001, .005)
ROLLOUTS = {1: 2048, 4: 512, 12: 192, 24: 128}
PROTOCOL = {
    "selection": "Highest unrounded mean final-checkpoint net return; equal weight to seed-fold cells and episodes within a cell. Exact ties use listed candidate order starting with the incumbent.",
    "A": {"coefficients": COEFFICIENTS, "seeds": SEEDS},
    "B": {"hours": INTERVALS, "seeds": SEEDS},
    "C": {"gamma": GAMMAS, "entropy": ENTROPIES, "screen_seeds": [42], "confirmation_seeds": SEEDS,
          "rule": "Screen on all three folds at seed 42. Confirm only the screen winner against the incumbent across all seeds and folds. Confirm gamma before screening entropy.",
          "maximum_new_development_runs": 27},
    "folds": FOLDS, "hours_requested": 100_000, "episode_market_hours": 1440,
    "primary_evaluation_market_hours": 720, "rollout_decisions": ROLLOUTS,
    "original_validation": "Secondary only; never enters configuration selection.",
    "regimes": "Episode BTC return >=5% rising, <=-5% falling, otherwise sideways. Hourly-population-std annualized using sqrt(8760), >=55% high volatility.",
}


@dataclass(frozen=True)
class Spec:
    turnover: float = 0.
    interval: int = 1
    hourly_gamma: float = .99
    entropy: float = .01

    @property
    def key(self):
        return f"t{self.turnover:g}-h{self.interval}-g{self.hourly_gamma:g}-e{self.entropy:g}"


def config_for(spec, seed, hours=100_000):
    n_steps = ROLLOUTS[spec.interval]
    decisions = (hours + spec.interval - 1) // spec.interval
    return PPOConfig(
        environment_version="v4", decision_hours=spec.interval, hourly_gamma=spec.hourly_gamma,
        gamma=spec.hourly_gamma ** spec.interval, gae_lambda=.95 ** spec.interval,
        ent_coef=spec.entropy, seed=seed, reward_config={"lambda_turnover": spec.turnover, "lambda_drawdown": 0.},
        n_steps=n_steps, total_timesteps=decisions, validation_episode_steps=720, resumable=True,
        milestones=[decisions], checkpoint_every=max(1, 20_480 // spec.interval),
        validation_every=max(1, 50_000 // spec.interval),
    )


def load_model(path, meta, env):
    model = PPO.load(path, env=env, device="cpu")
    expected = {key: meta[key] for key in ("environment_version", "environment", "reward_configuration")}
    if (meta["model_version"] != "ppo_v4" or getattr(model, "reward_experiment_signature", None) != expected
            or env.decision_hours != expected["environment"]["decision_hours"]
            or env.hourly_gamma != expected["environment"]["hourly_gamma"]
            or vars(env.reward_model) != expected["reward_configuration"]
            or model.gamma != env.hourly_gamma ** env.decision_hours
            or model.gae_lambda != .95 ** env.decision_hours):
        raise ValueError("Incompatible V4 checkpoint")
    return model


def run_job(job):
    root, partition, spec, seed, resume, hours = job
    splits = SPLIT_DIR if partition == "original" else root / "folds" / partition
    normalizer = DEFAULT_PARAMETERS if partition == "original" else splits / "normalizer.json"
    directory = root / partition / spec.key / f"seed-{seed}"
    output = directory / "primary.json"
    if output.exists() and resume:
        return json.loads(output.read_text())
    config = config_for(spec, seed, hours)
    trained = train(config, directory, splits=splits, parameters=normalizer, resume=resume)
    meta = json.loads((directory / "metadata.json").read_text())
    env = CryptoTradingEnvV4(load_validation_partition(splits), FeatureProcessor.load(directory / "feature-normalization.json"),
                             mode="validation", **{**meta["environment"], "episode_steps": 720})
    scores = {}
    for checkpoint in ("final", "best"):
        model = load_model(directory / f"{checkpoint}.zip", meta, env)
        episodes = [metrics(*policy_episode(env, model, start)) for start in env.evaluation_starts()]
        scores[checkpoint] = {"episodes": episodes, "score": sum(row["return"] for row in episodes) / len(episodes)}
    from old_versions.bitcoin.V3.evaluate_ppo_v3 import training_diagnostics
    reward, _ = training_diagnostics(directory, trained["actual_timesteps"])
    result = {"spec": asdict(spec), "partition": partition, "seed": seed, "training": trained,
              **scores, "reward_diagnostics": reward}
    _write_json(output, result)
    print(f"{partition} {spec.key} seed {seed}: {scores['final']['score']:+.2%}", flush=True)
    return result


def run_suite(root, jobs, resume=False, smoke_only=False):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "protocol.json"
    protocol = json.loads(json.dumps(PROTOCOL))
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Saved research protocol differs")
    if not path.exists():
        _write_json(path, PROTOCOL)
    smoke = root / "smoke"
    smoke_summary = smoke / "training_summary.json"
    if not smoke_summary.exists():
        for interval in INTERVALS:
            env = CryptoTradingEnvV4.from_split("validation", decision_hours=interval,
                reward_config={"lambda_turnover": .5, "lambda_drawdown": 0.})
            check_env(env, warn=True)
        summary = train(config_for(Spec(.5, 4), 42, hours=2048), smoke, resume=resume)
        if not summary["reload_verified"] or summary["simulated_market_hours"] != 2048:
            raise RuntimeError("V4 smoke gate failed")
    if smoke_only:
        return
    prepare_folds(root / "folds")
    stages, cache = {}, {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        def evaluate(name, specs, seeds=SEEDS, partitions=tuple(FOLDS)):
            specs = list(dict.fromkeys(specs))
            keys = list(itertools.product(partitions, specs, seeds))
            missing = [key for key in keys if key not in cache]
            inputs = [(root, fold, spec, seed, resume, 100_000) for fold, spec, seed in missing]
            for key, result in zip(missing, pool.map(run_job, inputs)):
                cache[key] = result
            scores = {spec.key: sum(cache[fold, spec, seed]["final"]["score"] for fold in partitions for seed in seeds)
                      / (len(partitions) * len(seeds)) for spec in specs}
            winner = max(specs, key=lambda spec: scores[spec.key])
            stages[name] = {"candidates": [asdict(spec) for spec in specs], "seeds": list(seeds),
                            "partitions": list(partitions), "scores": scores, "winner": asdict(winner)}
            _write_json(root / "selection.json", stages)
            print(f"{name} winner: {winner.key}", flush=True)
            return winner

        a = [Spec(coefficient) for coefficient in COEFFICIENTS]
        base = evaluate("A-turnover", a)
        b = [replace(base, interval=hours) for hours in INTERVALS]
        base = evaluate("B-interval", b)
        gamma = evaluate("C-gamma-screen", [replace(base, hourly_gamma=g) for g in GAMMAS], seeds=(42,))
        base = evaluate("C-gamma-confirm", [base, gamma])
        entropy = evaluate("C-entropy-screen", [replace(base, entropy=e) for e in ENTROPIES], seeds=(42,))
        selected = evaluate("C-entropy-confirm", [base, entropy])
        evaluate("Original-secondary", [*a, *b, base, selected], partitions=("original",))
        _write_json(root / "selected.json", asdict(selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run_suite(args.root, args.jobs, args.resume, args.smoke_only)


if __name__ == "__main__":
    main()

"""Train and version the first CryptoRL PPO model using train.csv only."""

import argparse
import csv
import gzip
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
from time import perf_counter, time
from zipfile import ZipFile

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
import torch

from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR, load_training_data
from old_versions.bitcoin.V1.evaluate_ppo import aggregate, episode_metrics, run_episode
from old_versions.bitcoin.shared.feature_processor import DEFAULT_PARAMETERS, FEATURES, FeatureProcessor
from old_versions.bitcoin.shared.historical_data import _atomic_write
from old_versions.bitcoin.V1.trading_env_v1 import PORTFOLIO_FEATURES, CryptoTradingEnvV1
from old_versions.bitcoin.V2.trading_env_v2 import PORTFOLIO_FEATURES_V2, TARGETS, CryptoTradingEnvV2
from old_versions.bitcoin.V4.trading_env_v4 import CryptoTradingEnvV4


@dataclass
class PPOConfig:
    policy: str = "MlpPolicy"
    actor_layers: list = field(default_factory=lambda: [64, 64])
    critic_layers: list = field(default_factory=lambda: [64, 64])
    activation: str = "Tanh"
    learning_rate: float = 0.0003
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 42
    device: str = "cpu"
    total_timesteps: int = 10_000
    checkpoint_every: int = 2048
    validation_every: int = 2048
    torch_threads: int = 1
    milestones: list = field(default_factory=list)
    validation_episode_steps: int | None = None
    resumable: bool = False
    environment_version: str = "v1"
    rebalance_threshold: float = 0.05
    reward_config: dict | None = None
    decision_hours: int | None = None
    hourly_gamma: float = .99
    recurrent_hidden: int | None = None


ENVIRONMENT = {
    "initial_cash": 10_000.0, "episode_steps": 1440, "transaction_fraction": 0.25,
    "fee": 0.001, "slippage": 0.0005,
}
SELECTION_METRIC = "Highest mean net validation episode return; ties keep earliest checkpoint"


def _write_json(path, data):
    _atomic_write(path, lambda stream: print(json.dumps(data, indent=2, allow_nan=False), file=stream))


def build_model(env, config):
    expected = getattr(env, "feature_observation_size", 269) if config.environment_version == "v5" else 269
    if env.observation_space.shape != (expected,) or env.observation_space.dtype != np.float32:
        raise ValueError("Unexpected PPO observation schema")
    expected_actions = len(TARGETS) if config.environment_version == "v2" else 3
    expected_bound = 1 if config.environment_version == "v2" else 2
    if (env.action_space.n != expected_actions or env.action_space.start != 0
            or env.observation_space.high[-1] != expected_bound):
        raise ValueError("Environment observation and action schemas do not match the PPO version")
    kwargs = asdict(config)
    for key in ("actor_layers", "critic_layers", "activation", "total_timesteps",
                "checkpoint_every", "validation_every", "torch_threads", "milestones",
                "validation_episode_steps", "resumable", "environment_version", "rebalance_threshold",
                "reward_config", "decision_hours", "hourly_gamma", "recurrent_hidden"):
        kwargs.pop(key)
    policy_kwargs = {
            "net_arch": {"pi": config.actor_layers, "vf": config.critic_layers},
            "activation_fn": getattr(torch.nn, config.activation),
    }
    if config.recurrent_hidden is not None:
        policy_kwargs.update(lstm_hidden_size=config.recurrent_hidden, n_lstm_layers=1,
                             shared_lstm=False, enable_critic_lstm=True)
    return algorithm_class(config)(env=env, **kwargs, policy_kwargs=policy_kwargs)


def algorithm_class(config):
    if config.recurrent_hidden is None:
        return PPO
    from sb3_contrib import RecurrentPPO

    return RecurrentPPO


class TrainingLog(BaseCallback):
    def __init__(self, directory, validation, config, *, final_only=False):
        super().__init__()
        self.directory = directory
        self.validation = validation
        self.config = config
        self.started = perf_counter()
        self.best_return = -math.inf
        self.best_step = None
        self.last_checkpoint = self.last_validation = 0
        self.resume_step = 0
        self.reward_rows = []
        self.market_hours = 0
        self.final_only = final_only

    def _on_step(self):
        if self.config.recurrent_hidden is not None:
            states = self.locals["lstm_states"]
            if any(not torch.isfinite(state).all() for pair in states for state in pair):
                raise FloatingPointError("Non-finite recurrent rollout state")
        for key in ("new_obs", "rewards"):
            if not np.isfinite(self.locals[key]).all():
                raise FloatingPointError(f"Non-finite {key} at step {self.num_timesteps}")
        for info in self.locals["infos"]:
            if "terminal_observation" in info and not np.isfinite(info["terminal_observation"]).all():
                raise FloatingPointError("Non-finite terminal observation")
            if self.config.reward_config is not None:
                monitor = self.training_env.envs[0]
                done = "episode" in info
                self.market_hours += info.get("market_hours", 0)
                self.reward_rows.append({
                    "step": self.num_timesteps, "episode": len(monitor.episode_returns) + (not done),
                    **({"market_hours": info["market_hours"]} if self.config.decision_hours is not None else {}),
                    "episode_finished": int(done),
                    **{key: info[key] for key in (
                        "base_return_reward", "executed_turnover", "turnover_penalty",
                        "drawdown", "drawdown_increase", "drawdown_penalty", "shaped_reward",
                        "portfolio_value", "step_fee", "step_slippage", "executed_notional",
                        "pre_trade_equity",
                    )},
                })
        if self.config.decision_hours is not None:
            for index, info in enumerate(self.locals["infos"]):
                hours = info["market_hours"]
                if info.get("TimeLimit.truncated") and hours < self.config.decision_hours:
                    # SB3 adds gamma * V for a timeout after this hook. Correct
                    # its discount on shortened intervals without altering the ledger.
                    with torch.no_grad():
                        obs, _ = self.model.policy.obs_to_tensor(info["terminal_observation"])
                        if self.config.recurrent_hidden is None:
                            value = self.model.policy.predict_values(obs).item()
                        else:
                            state = tuple(part[:, index:index + 1, :].contiguous()
                                          for part in self.locals["lstm_states"].vf)
                            mask = torch.zeros(1, device=self.model.device)
                            value = self.model.policy.predict_values(obs, state, mask).item()
                    adjustment = (self.config.hourly_gamma ** hours - self.model.gamma) * value
                    if not math.isfinite(adjustment):
                        raise FloatingPointError("Non-finite shortened-interval bootstrap")
                    self.locals["rewards"][index] += adjustment
        return True

    def _validate(self):
        # Predict with an independent policy, so eval mode cannot alter the live training policy.
        with torch.random.fork_rng(devices=[]):
            policy = type(self.model.policy)(
                self.model.observation_space, self.model.action_space,
                lambda _: 0.0, **self.model.policy_kwargs,
            )
            policy.load_state_dict(self.model.policy.state_dict())
            episodes = []
            for start in self.validation.evaluation_starts():
                if self.config.decision_hours is not None:
                    from old_versions.bitcoin.shared.phase8_metrics import policy_episode
                    choose = None
                    if self.config.recurrent_hidden is not None:
                        from old_versions.bitcoin.shared.recurrent_inference import RecurrentInference

                        choose = RecurrentInference(policy).choose
                    initial, steps, _ = policy_episode(self.validation, policy, start, choose=choose)
                else:
                    initial, steps = run_episode(
                        self.validation, lambda obs, _: policy.predict(obs, deterministic=True)[0], start
                    )
                episodes.append(episode_metrics(initial, steps))
        results = aggregate(episodes)
        with (self.directory / "validation.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps({"timesteps": self.num_timesteps, **results, "per_episode": episodes},
                             allow_nan=False), file=stream)
        for key in ("mean_episode_return", "worst_episode_drawdown", "trades", "fees", "slippage"):
            self.logger.record(f"validation/{key}", results[key])
        if results["mean_episode_return"] > self.best_return:
            self.best_return = results["mean_episode_return"]
            self.best_step = self.num_timesteps
            self.model.save(self.directory / "best.zip")

    def _publish_update(self, *, final=False):
        step = self.num_timesteps
        if step <= self.resume_step:
            return
        if self.reward_rows:
            path = Path(self.logger.dir) / "reward_steps.csv.gz"
            first = not path.exists()
            with gzip.open(path, "at", compresslevel=1 if self.config.decision_hours is not None else 9,
                           newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.reward_rows[0]))
                if first:
                    writer.writeheader()
                writer.writerows(self.reward_rows)
            for key in ("base_return_reward", "turnover_penalty", "drawdown_penalty", "shaped_reward"):
                self.logger.record(f"reward/{key}", np.mean([row[key] for row in self.reward_rows]))
            self.reward_rows.clear()
        if any(not torch.isfinite(parameter).all() for parameter in self.model.policy.parameters()):
            raise FloatingPointError(f"Non-finite model parameters at step {step}")
        for key, value in self.logger.name_to_value.items():
            if key.startswith("train/") and not np.isfinite(value):
                raise FloatingPointError(f"Non-finite {key} at step {step}")
        entropy_loss = self.logger.name_to_value.get("train/entropy_loss")
        if entropy_loss is not None:
            self.logger.record("train/entropy", -entropy_loss)
        milestone = any(step - self.config.n_steps < target <= step for target in self.config.milestones)
        validated = final or milestone or step // self.config.validation_every > self.last_validation // self.config.validation_every
        if validated and not self.final_only:
            self._validate()
            self.last_validation = step
        if self.model.ep_info_buffer:
            self.logger.record("rollout/ep_rew_mean", np.mean([ep["r"] for ep in self.model.ep_info_buffer]))
            self.logger.record("rollout/ep_len_mean", np.mean([ep["l"] for ep in self.model.ep_info_buffer]))
        self.logger.record("time/total_timesteps", step)
        self.logger.record("time/elapsed_seconds", perf_counter() - self.started)
        self.logger.dump(step)
        _write_json(self.directory / "runtime.json", {"pid": os.getpid(), "heartbeat": time(), "state": "training"})
        if (final or milestone or (validated and (self.config.environment_version == "v2"
                                                   or self.config.reward_config is not None))
                or step // self.config.checkpoint_every > self.last_checkpoint // self.config.checkpoint_every):
            self.last_checkpoint = step
            path = self.directory / "checkpoints" / f"step_{step:08d}.zip"
            if self.config.resumable:
                self.model.experiment_resume_state = self._resume_state()
            self.model.save(path.with_suffix(".partial.zip"))
            path.with_suffix(".partial.zip").replace(path)
            if self.config.resumable:
                del self.model.experiment_resume_state

    def _resume_state(self):
        monitor = self.training_env.envs[0]
        env = monitor.unwrapped
        keys = ("_index", "_steps", "_finished", "cash", "btc", "portfolio_value",
                "peak_portfolio_value", "drawdown", "max_drawdown", "total_fees",
                "previous_action", "_trades", "_np_random", "_np_random_seed")
        if isinstance(env, CryptoTradingEnvV2):
            keys += ("previous_target",)
        return {
            "env": {key: getattr(env, key) for key in keys},
            "monitor": {key: getattr(monitor, key) for key in
                        ("rewards", "needs_reset", "total_steps", "episode_returns",
                         "episode_lengths", "episode_times", "current_reset_info")},
            "rng": (random.getstate(), np.random.get_state(), torch.random.get_rng_state()),
            "clock": perf_counter() - self.started,
            "validation": (self.best_return, self.best_step, self.last_validation),
            "market_hours": self.market_hours,
            **({"recurrent": self.model._last_lstm_states} if self.config.recurrent_hidden is not None else {}),
        }

    def restore(self, model):
        state = model.experiment_resume_state
        del model.experiment_resume_state
        monitor = model.get_env().envs[0]
        vars(monitor.unwrapped).update(state["env"])
        vars(monitor).update(state["monitor"])
        python_rng, numpy_rng, torch_rng = state["rng"]
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.random.set_rng_state(torch_rng)
        self.started -= state["clock"]
        self.best_return, self.best_step, self.last_validation = state["validation"]
        self.resume_step = self.last_checkpoint = model.num_timesteps
        self.market_hours = state.get("market_hours", 0)
        if self.config.recurrent_hidden is not None:
            model._last_lstm_states = state["recurrent"]

    def _on_rollout_start(self):
        # SB3 has already optimized the previous rollout when the next one starts.
        self._publish_update()

    def _on_training_end(self):
        self._publish_update(final=True)


def train(config, run_dir, *, splits=SPLIT_DIR, parameters=DEFAULT_PARAMETERS, environment=None,
          resume=False, feature_processor_factory=None, evaluation_schedule=None, final_only=False):
    for name in ("total_timesteps", "checkpoint_every", "validation_every", "torch_threads"):
        if type(getattr(config, name)) is not int or getattr(config, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config.batch_size < 2 or config.n_steps % config.batch_size:
        raise ValueError("batch_size must be at least two and divide n_steps")
    torch.set_num_threads(config.torch_threads)
    settings = {**ENVIRONMENT, **(environment or {})}
    env_class = {"v1": CryptoTradingEnvV1, "v2": CryptoTradingEnvV2,
                 "v4": CryptoTradingEnvV4, "v5": CryptoTradingEnvV4,
                 "v6": CryptoTradingEnvV4}[config.environment_version]
    if config.environment_version == "v2":
        settings.pop("transaction_fraction")
        settings["rebalance_threshold"] = config.rebalance_threshold
    if config.reward_config is not None:
        settings["reward_config"] = config.reward_config
    if config.environment_version in ("v4", "v5", "v6"):
        settings.update(decision_hours=config.decision_hours, hourly_gamma=config.hourly_gamma)
        if config.gamma != config.hourly_gamma ** config.decision_hours:
            raise ValueError("V4 gamma must equal hourly_gamma ** decision_hours")
    splits, run_dir = Path(splits), Path(run_dir)
    manifest = json.loads((splits / "manifest.json").read_text())
    source_parameters = Path(parameters).read_bytes()
    train_candles, validation_candles = load_training_data(splits)
    if final_only:
        import pandas as pd

        train_candles = pd.concat([train_candles, validation_candles], ignore_index=True)
    run_dir.mkdir(parents=True, exist_ok=resume)
    saved_parameters = run_dir / "feature-normalization.json"
    if resume and saved_parameters.exists():
        if saved_parameters.read_bytes() != source_parameters:
            raise ValueError("Normalization parameters differ from the saved experiment")
    else:
        saved_parameters.write_bytes(source_parameters)
    processor = (FeatureProcessor.load(saved_parameters) if feature_processor_factory is None
                 else feature_processor_factory(saved_parameters, "train", train_candles))
    training = env_class(train_candles, processor, mode="train", **settings)
    validation_settings = {**settings, "episode_steps": config.validation_episode_steps or settings["episode_steps"]}
    validation_processor = (processor if feature_processor_factory is None
                            else feature_processor_factory(saved_parameters, "validation", train_candles))
    validation = env_class(validation_candles, validation_processor, mode="validation", **validation_settings)
    if evaluation_schedule is not None:
        import pandas as pd
        schedule = tuple(pd.to_datetime(evaluation_schedule, utc=True))
        if not schedule or not set(schedule) <= set(validation._times[validation._starts]):
            raise ValueError("Evaluation schedule is outside eligible starts")
        validation._evaluation_schedule = schedule
    if config.environment_version == "v5":
        training.feature_observation_size = processor.market_size + 5
    (run_dir / "checkpoints").mkdir(exist_ok=resume)
    model = build_model(training, config)
    initial_params = [parameter.detach().clone() for parameter in model.policy.parameters()]
    parameter_count = sum(parameter.numel() for parameter in initial_params)
    dataset = {name: manifest["partitions"][name] for name in ("train", "validation")}
    configuration = asdict(config)
    if config.recurrent_hidden is None:
        configuration.pop("recurrent_hidden")
    if config.decision_hours is None:
        configuration.pop("decision_hours")
        configuration.pop("hourly_gamma")
    if config.reward_config is None:
        configuration.pop("reward_config")
    if config.environment_version == "v1":
        configuration.pop("environment_version")
        configuration.pop("rebalance_threshold")
    metadata = {
        "model_version": f"ppo_{config.environment_version}" if config.environment_version in ("v4", "v5", "v6") else
                         "ppo_v3" if config.reward_config is not None else f"ppo_{config.environment_version}",
        "configuration": configuration,
        "environment": settings,
        "observation_shape": list(training.observation_space.shape),
        "observation_dtype": str(training.observation_space.dtype),
        "market_feature_order": FEATURES,
        "portfolio_feature_order": PORTFOLIO_FEATURES_V2 if config.environment_version == "v2" else PORTFOLIO_FEATURES,
        "market_lookback": processor.lookback,
        "actions": list(TARGETS) if config.environment_version == "v2" else ["Hold", "Buy", "Sell"],
        "parameter_count": parameter_count,
        "normalization_sha256": sha256(source_parameters).hexdigest(),
        "dataset": {"source": manifest["source"], "interval": manifest["interval"], **dataset},
        "selection_metric": SELECTION_METRIC,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in
                         ("stable-baselines3", "torch", "gymnasium", "numpy", "pandas", "tensorboard", "matplotlib")},
    }
    if config.reward_config is not None:
        metadata["environment_version"] = config.environment_version
        metadata["reward_configuration"] = config.reward_config
        model.reward_experiment_signature = {
            "environment_version": config.environment_version,
            "environment": settings,
            "reward_configuration": config.reward_config,
        }
        if config.environment_version == "v5":
            signature = {"feature_schema": processor.schema, "normalization_sha256": metadata["normalization_sha256"],
                         "feature_configuration": processor.config, "common_coverage": processor.common,
                         "evaluation_schedule": [stamp.isoformat() for stamp in validation.evaluation_starts()]}
            metadata.update(signature)
            metadata["market_feature_order"] = [name for block in processor.schema for name in block["features"]]
            model.reward_experiment_signature.update(signature)
        if config.environment_version == "v6":
            architecture = {"policy": config.policy, "actor": config.actor_layers, "critic": config.critic_layers,
                            "activation": config.activation, "lstm_hidden": config.recurrent_hidden,
                            "lstm_layers": int(config.recurrent_hidden is not None),
                            "separate_actor_critic_lstm": config.recurrent_hidden is not None,
                            "parameters": parameter_count}
            metadata["architecture"] = architecture
            model.reward_experiment_signature.update({
                "architecture": architecture, "normalization_sha256": metadata["normalization_sha256"],
                "evaluation_schedule": [stamp.isoformat() for stamp in validation.evaluation_starts()],
            })
            metadata["evaluation_schedule"] = model.reward_experiment_signature["evaluation_schedule"]
            if config.recurrent_hidden is not None:
                metadata["dependencies"]["sb3-contrib"] = version("sb3-contrib")
    metadata_path = run_dir / "metadata.json"
    if final_only:
        metadata["final_only"] = True
        metadata["selection_metric"] = "Fixed training budget; no checkpoint selection"
        metadata["combined_training_rows"] = len(train_candles)
    if resume and metadata_path.exists():
        if json.loads(metadata_path.read_text()) != json.loads(json.dumps(metadata)):
            raise ValueError("Experiment configuration, dependencies or dataset changed")
        if (run_dir / "training_summary.json").exists():
            return json.loads((run_dir / "training_summary.json").read_text())
    else:
        _write_json(metadata_path, metadata)
    checkpoints = sorted((run_dir / "checkpoints").glob("step_????????.zip")) if resume else []
    log_dir = run_dir / "logs"
    if resume and log_dir.exists():
        log_dir = run_dir / f"logs-resume-{len(list(run_dir.glob('logs*'))):03d}"
    logger = configure(str(log_dir), ["csv", "json", "tensorboard"])
    callback = TrainingLog(run_dir, validation, config, final_only=final_only)
    if checkpoints:
        signature = getattr(model, "reward_experiment_signature", None)
        model = algorithm_class(config).load(checkpoints[-1], env=training, device=config.device, force_reset=False)
        if signature != getattr(model, "reward_experiment_signature", None):
            raise ValueError("Checkpoint reward or environment configuration differs")
        callback.restore(model)
    model.set_logger(logger)
    _write_json(run_dir / "runtime.json", {"pid": os.getpid(), "heartbeat": time(), "state": "training"})
    try:
        remaining = config.total_timesteps - model.num_timesteps
        if remaining > 0:
            model.learn(remaining, callback=callback, log_interval=None, reset_num_timesteps=not checkpoints)
        duration = perf_counter() - callback.started
    finally:
        logger.close()
        _write_json(run_dir / "runtime.json", {"pid": os.getpid(), "heartbeat": time(), "state": "stopped"})
    changed = sum(int(torch.count_nonzero(before != after)) for before, after in
                  zip(initial_params, model.policy.parameters()))
    if not changed:
        raise RuntimeError("PPO completed without changing policy parameters")
    final_path = run_dir / "final.zip"
    model.save(final_path)
    with ZipFile(final_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Saved model ZIP failed integrity verification")
    loaded = algorithm_class(config).load(final_path, device="cpu")
    observation, _ = validation.reset()
    if config.recurrent_hidden is not None:
        from old_versions.bitcoin.shared.recurrent_inference import sequence

        observations = [observation]
        for _ in range(7):
            obs, _, term, trunc, _ = validation.step(0)
            observations.append(obs)
            if term or trunc:
                break
        actions, states = sequence(model, observations)
        for _ in range(2):
            replayed, reloaded_states = sequence(loaded, observations)
            if replayed != actions or any(not np.array_equal(a, b)
                for left, right in zip(states, reloaded_states) for a, b in zip(left, right)):
                raise RuntimeError("Recurrent reload changed the deterministic sequence")
        if not all(validation.action_space.contains(action) for action in actions):
            raise RuntimeError("Recurrent reload produced an invalid action")
        original = actions[0]
    else:
        original = int(model.predict(observation, deterministic=True)[0])
        reloaded = [int(loaded.predict(observation, deterministic=True)[0]) for _ in range(3)]
        if reloaded != [original] * 3 or not validation.action_space.contains(original):
            raise RuntimeError("Reloaded model failed deterministic action verification")
    summary = {
        "requested_timesteps": config.total_timesteps,
        "actual_timesteps": model.num_timesteps,
        "duration_seconds": duration,
        "parameter_count": parameter_count,
        "changed_parameters": changed,
        "best_step": callback.best_step,
        "best_mean_validation_return": None if final_only else callback.best_return,
        "reload_verified": True,
        "reloaded_action": original,
    }
    if config.decision_hours is not None:
        summary["simulated_market_hours"] = callback.market_hours
    _write_json(run_dir / "training_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="JSON overrides for PPOConfig")
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    parser.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    kwargs = json.loads(args.config.read_text()) if args.config else {}
    if args.timesteps is not None:
        kwargs["total_timesteps"] = args.timesteps
    if args.seed is not None:
        kwargs["seed"] = args.seed
    summary = train(PPOConfig(**kwargs), args.run_dir, splits=args.splits, parameters=args.parameters,
                    resume=args.resume)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

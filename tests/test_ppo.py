import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from old_versions.bitcoin.shared.dataset_split import build_splits, load_validation_partition
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.historical_data import CACHE_FIELDS, HOUR
from old_versions.bitcoin.V1.trading_env_v1 import CryptoTradingEnvV1


HAS_PPO = all(importlib.util.find_spec(package) for package in ("stable_baselines3", "tensorboard"))


def candles(size=2200):
    hours = np.arange(size)
    prices = 100 + 8 * np.sin(hours / 12) + hours / 40
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=size, freq="h", tz="UTC"),
        "open": prices, "high": prices, "low": prices, "close": prices,
        "volume": 100 + hours % 13, "trades": 1, "source": "archive",
    })


@unittest.skipUnless(HAS_PPO, "Install requirements/requirements-ppo.txt")
class PPOTests(unittest.TestCase):
    def test_model_initialization_and_deterministic_inference(self):
        from old_versions.bitcoin.V1.train_ppo import PPOConfig, build_model
        import torch

        torch.set_num_threads(1)
        data = candles(400)
        processor = FeatureProcessor().fit(data.iloc[:300])
        env = CryptoTradingEnvV1(data, processor, episode_steps=8)
        model = build_model(env, PPOConfig())
        self.assertEqual(sum(p.numel() for p in model.policy.parameters()), 43_140)
        self.assertEqual(model.observation_space.shape, (269,))
        self.assertEqual(model.action_space.n, 3)
        observation, _ = env.reset(seed=42)
        actions = [int(model.predict(observation, deterministic=True)[0]) for _ in range(3)]
        self.assertEqual(len(set(actions)), 1)
        self.assertTrue(env.action_space.contains(actions[0]))

    def test_short_training_reloads_and_keeps_partitions_isolated(self):
        from stable_baselines3 import PPO
        from old_versions.bitcoin.V1.evaluate_ppo import evaluate
        from old_versions.bitcoin.V1.train_ppo import PPOConfig, train
        import torch

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, split = root / "source.csv", root / "splits"
            data = candles()
            data[CACHE_FIELDS].to_csv(source, index=False)
            manifest = build_splits(source, split)
            (split / "test.csv").unlink()
            processor = FeatureProcessor().fit(data.iloc[:manifest["partitions"]["train"]["rows"]])
            parameters = root / "parameters.json"
            processor.save(parameters)
            config = PPOConfig(total_timesteps=33, n_steps=32, batch_size=16, n_epochs=1,
                               checkpoint_every=32, validation_every=32)
            run = root / "run"
            calls = {"train": 0, "validation": 0}
            step = CryptoTradingEnvV1.step

            def track_step(env, action):
                calls[env.mode] += 1
                self.assertTrue(env.observation_space.contains(env._observation()))
                result = step(env, action)
                spec = manifest["partitions"][env.mode]
                self.assertLessEqual(result[-1]["timestamp"], pd.Timestamp(spec["end_utc_exclusive"]))
                self.assertGreater(result[-1]["timestamp"], pd.Timestamp(spec["start_utc_inclusive"]))
                return result

            with patch.object(CryptoTradingEnvV1, "step", track_step):
                summary = train(config, run, splits=split, parameters=parameters,
                                environment={"episode_steps": 16})
            self.assertEqual(summary["actual_timesteps"], 64)
            self.assertEqual(calls["train"], 64)
            self.assertGreater(calls["validation"], 0)
            self.assertGreater(summary["changed_parameters"], 0)
            self.assertTrue(summary["reload_verified"])
            self.assertEqual(len(list((run / "checkpoints").glob("*.zip"))), 2)
            self.assertTrue((run / "best.zip").is_file())
            self.assertTrue(list((run / "logs").glob("events.out.tfevents.*")))
            progress = [json.loads(line) for line in (run / "logs/progress.json").read_text().splitlines()]
            self.assertEqual([row["time/total_timesteps"] for row in progress], [32, 64])
            self.assertTrue(np.isfinite(progress[-1]["train/policy_gradient_loss"]))

            model = PPO.load(run / "final.zip", device="cpu")
            less_validation = root / "less-validation"
            train(replace(config, validation_every=64), less_validation, splits=split,
                  parameters=parameters, environment={"episode_steps": 16})
            other_model = PPO.load(less_validation / "final.zip", device="cpu")
            for parameter, other in zip(model.policy.parameters(), other_model.policy.parameters()):
                self.assertTrue(torch.equal(parameter, other))
            (split / "train.csv").unlink()
            validation = load_validation_partition(split)
            env = CryptoTradingEnvV1(validation, processor, mode="validation", episode_steps=16)
            benchmark = CryptoTradingEnvV1(validation, processor, mode="validation",
                                           episode_steps=16, transaction_fraction=1)
            report, traces = evaluate(model, env, benchmark, 42)
            repeat, _ = evaluate(model, env, benchmark, 42)
            self.assertEqual(report, repeat)
            for episode, trace in zip(report["episodes"], traces):
                cash = episode["Cash"]
                self.assertEqual((cash["final_value"], cash["trades"], cash["fees"]), (10_000, 0, 0))
                hold = episode["Buy and hold"]
                _, steps = trace["Buy and hold"]
                fill = steps[0]["trade"]
                opening = fill["reference_open"]
                quantity = 10_000 / 1.001 / (opening * 1.0005)
                self.assertEqual(hold["trades"], 1)
                self.assertAlmostEqual(hold["final_value"], quantity * steps[-1]["price"])
                self.assertAlmostEqual(hold["fees"], 10_000 - 10_000 / 1.001)
                self.assertAlmostEqual(hold["slippage"], quantity * opening * 0.0005)
                self.assertEqual(hold["actions"], {"buy": 1, "sell": 0, "hold": 15})

    def test_evaluation_windows_do_not_share_market_history(self):
        data = candles()
        processor = FeatureProcessor().fit(data.iloc[:500])
        env = CryptoTradingEnvV1(data, processor, mode="validation", episode_steps=250)
        starts = env.evaluation_starts()
        self.assertGreater(len(starts), 1)
        for earlier, later in zip(starts, starts[1:]):
            self.assertGreaterEqual(later - earlier, (250 + processor.required_candles) * HOUR)


if __name__ == "__main__":
    unittest.main()

from dataclasses import replace
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from old_versions.bitcoin.shared.dataset_split import build_splits, load_training_data
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.historical_data import CACHE_FIELDS
from old_versions.bitcoin.shared.phase8_folds import prepare_folds
from old_versions.bitcoin.shared.phase8_metrics import policy_episode
from test_ppo import candles
from old_versions.bitcoin.V1.trading_env_v1 import BUY, HOLD, CryptoTradingEnvV1
from old_versions.bitcoin.V4.trading_env_v4 import INTERVALS, CryptoTradingEnvV4


REWARD = {"lambda_turnover": .5, "lambda_drawdown": 0.}


class Phase8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = candles(2400)
        cls.processor = FeatureProcessor().fit(cls.data.iloc[:1500])

    def env(self, interval, steps=24, data=None):
        return CryptoTradingEnvV4(self.data if data is None else data, self.processor, mode="validation",
                                  episode_steps=steps, decision_hours=interval, reward_config=REWARD)

    def test_schedule_and_discounted_hourly_return(self):
        original = CryptoTradingEnvV1(self.data, self.processor, mode="validation",
                                      episode_steps=24, reward_config=REWARD)
        for interval in INTERVALS:
            with self.subTest(interval=interval):
                expected_obs, _ = original.reset()
                env = self.env(interval)
                observed, _ = env.reset()
                np.testing.assert_array_equal(expected_obs, observed)
                observation, reward, _, _, info = env.step(BUY)
                rewards = []
                for i in range(interval):
                    obs, raw, _, _, record = original.step(BUY if i == 0 else HOLD)
                    rewards.append(raw * .99 ** i)
                    self.assertEqual(info["hourly"][i]["portfolio_value"], record["portfolio_value"])
                    self.assertEqual(info["hourly"][i]["trade"] is not None, i == 0)
                self.assertAlmostEqual(reward, sum(rewards))
                np.testing.assert_array_equal(observation[:-1], obs[:-1])
                self.assertEqual(observation[-1], BUY)
                self.assertEqual(info["market_hours"], interval)
                self.assertAlmostEqual(info["executed_turnover"],
                                       info["executed_notional"] / info["pre_trade_equity"])

    def test_same_market_time_and_partial_interval(self):
        for interval in INTERVALS:
            env = self.env(interval, steps=25)
            initial, hourly, decisions = policy_episode(env, None, env.evaluation_starts()[0], choose=lambda *_: HOLD)
            self.assertEqual(len(hourly), 25)
            self.assertEqual(len(decisions), int(np.ceil(25 / interval)))
            self.assertEqual(hourly[-1]["timestamp"] - initial["timestamp"], pd.Timedelta(hours=25))
            self.assertTrue(all(row["trade"] is None for row in hourly))

    def test_gap_and_future_prices_do_not_change_earlier_decision(self):
        first = self.processor.required_candles - 1
        original = self.data.drop(index=first + 25)
        mutated = original.copy()
        mutated.loc[first + 5:, ["close", "open", "volume"]] *= 2
        env, altered = self.env(4, data=original), self.env(4, data=mutated)
        np.testing.assert_array_equal(env.reset()[0], altered.reset()[0])
        np.testing.assert_array_equal(env.step(BUY)[0], altered.step(BUY)[0])
        for _ in range(4):
            env.step(HOLD)
        _, _, term, trunc, info = env.step(HOLD)
        self.assertEqual((term, trunc), (True, False))
        self.assertEqual(len(info["hourly"]), 4)

    def test_fold_fits_only_earlier_data_and_does_not_open_holdout(self):
        rows = candles(5000)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.csv"
            rows[CACHE_FIELDS].to_csv(source, index=False)
            splits = root / "splits"
            build_splits(source, splits)
            (splits / "test.csv").unlink()
            output = root / "folds"
            fold = prepare_folds(output, splits, ranges={"first": ("2024-02-20", "2024-04-01")})["first"]
            a, b = load_training_data(output / "first")
            self.assertLess(a.timestamp.max(), b.timestamp.min())
            self.assertLessEqual(pd.Timestamp(fold["normalization_fit_last_close"]), b.timestamp.min())
            expected = FeatureProcessor().fit(a)._fitted_parameters()["mean"]
            saved = FeatureProcessor.load(output / "first/normalizer.json")._fitted_parameters()["mean"]
            np.testing.assert_allclose(expected, saved, rtol=1e-12)
            self.assertFalse((output / "first/test.csv").exists())

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("stable_baselines3", "tensorboard")),
                         "Install requirements/requirements-ppo.txt")
    def test_gamma_checkpoint_and_resume(self):
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
        from old_versions.bitcoin.V4.run_ppo_v4 import Spec, config_for, load_model
        from old_versions.bitcoin.V1.train_ppo import TrainingLog, train
        import json

        for interval in INTERVALS:
            c = config_for(Spec(.5, interval, .995), 42)
            self.assertEqual(c.gamma, .995 ** interval)
            self.assertEqual(c.gae_lambda, .95 ** interval)
            check_env(self.env(interval), warn=True)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rows = candles(2300)
            source = root / "data.csv"
            rows[CACHE_FIELDS].to_csv(source, index=False)
            splits = root / "splits"
            spec = build_splits(source, splits)
            (splits / "test.csv").unlink()
            params = root / "params.json"
            FeatureProcessor().fit(rows.iloc[:spec["partitions"]["train"]["rows"]]).save(params)
            config = replace(config_for(Spec(.5, 4), 42), total_timesteps=32, n_steps=16,
                             batch_size=8, n_epochs=1, milestones=[16, 32], validation_episode_steps=24)
            kwargs = {"splits": splits, "parameters": params, "environment": {"episode_steps": 25}}
            full, resumed = root / "full", root / "resume"
            train(config, full, **kwargs)
            publish = TrainingLog._publish_update

            def interrupt(callback, **kwargs):
                publish(callback, **kwargs)
                if callback.num_timesteps == 16:
                    raise InterruptedError

            with patch.object(TrainingLog, "_publish_update", interrupt):
                with self.assertRaises(InterruptedError):
                    train(config, resumed, **kwargs)
            result = train(config, resumed, resume=True, **kwargs)
            self.assertEqual(result["simulated_market_hours"], 116)
            one = PPO.load(full / "final.zip")
            two = PPO.load(resumed / "final.zip")
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(one.policy.parameters(), two.policy.parameters())))
            meta = json.loads((full / "metadata.json").read_text())
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                load_model(full / "final.zip", meta, self.env(12))


if __name__ == "__main__":
    unittest.main()

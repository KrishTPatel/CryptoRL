from dataclasses import replace
import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.historical_data import CACHE_FIELDS
from old_versions.bitcoin.shared.reward_components import PortfolioReward
from test_ppo import candles
from test_trading_env_v1 import bars
from old_versions.bitcoin.V1.trading_env_v1 import BUY, HOLD, CryptoTradingEnvV1
from old_versions.bitcoin.V2.trading_env_v2 import CryptoTradingEnvV2


class RewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = FeatureProcessor().fit(bars())
        cls.first = cls.processor.required_candles - 1

    def test_original_reward_for_positive_and_negative_returns(self):
        for value in (9000, 10000, 11000):
            with self.subTest(value=value):
                components = PortfolioReward().calculate(10000, value, 10200, 5000, .01, .02)
                self.assertEqual(components["shaped_reward"], 100 * (math.log(value) - math.log(10000)))
                self.assertEqual(components["turnover_penalty"], 0)
                self.assertEqual(components["drawdown_penalty"], 0)

    def test_components_and_drawdown_recovery(self):
        reward = PortfolioReward(.5, 5)
        low = reward.calculate(10000, 10100, 9800, 98, .02, .01)
        self.assertAlmostEqual(low["executed_turnover"], .01)
        self.assertAlmostEqual(low["turnover_penalty"], .005)
        self.assertEqual(low["drawdown_penalty"], 0)
        high = reward.calculate(10000, 9200, 9600, 7200, .03, .09)
        self.assertAlmostEqual(high["executed_turnover"], .75)
        self.assertAlmostEqual(high["drawdown_increase"], .06)
        self.assertAlmostEqual(high["drawdown_penalty"], .30)
        self.assertAlmostEqual(high["shaped_reward"], 100 * math.log(.92) - .375 - .30)
        self.assertEqual(reward.calculate(9500, 11000, 10000, 0, .05, 0)["drawdown_increase"], 0)

    def test_finite_inputs_and_coefficients(self):
        for coefficient in (-1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                PortfolioReward(lambda_turnover=coefficient)
        with self.assertRaises(ValueError):
            PortfolioReward().calculate(1, 0, 1, 0, 0, 0)

    def test_hold_gap_pre_trade_equity_and_no_double_accounting(self):
        frame = bars()
        frame.loc[self.first + 1:self.first + 3, ["open", "close"]] = [[100, 115], [95, 85], [110, 125]]
        settings = dict(mode="validation", episode_steps=3)
        plain = CryptoTradingEnvV1(frame, self.processor, **settings)
        shaped = CryptoTradingEnvV1(frame, self.processor, reward_config={
            "lambda_turnover": .5, "lambda_drawdown": 5,
        }, **settings)
        plain.reset()
        shaped.reset()
        for action in (BUY, HOLD, BUY):
            expected_open_equity = shaped.cash + shaped.btc * frame.open.iloc[shaped._index + self.first + 1]
            obs, raw, _, _, original = plain.step(action)
            new_obs, total, _, _, log = shaped.step(action)
            np.testing.assert_array_equal(obs, new_obs)
            self.assertEqual(log["portfolio_value"], original["portfolio_value"])
            self.assertEqual(log["total_fees"], original["total_fees"])
            self.assertEqual(log["base_return_reward"], raw)
            self.assertEqual(log["pre_trade_equity"], expected_open_equity)
            self.assertAlmostEqual(total, raw - log["turnover_penalty"] - log["drawdown_penalty"])
            self.assertTrue(np.isfinite(total))
            if action == HOLD:
                self.assertEqual(log["executed_turnover"], 0)
                self.assertGreater(log["drawdown_penalty"], 0)
            else:
                fill = log["trade"]
                self.assertEqual(log["executed_notional"], fill["execution_price"] * fill["quantity"])
                self.assertEqual(log["step_fee"], fill["fee"])
                self.assertEqual(log["step_slippage"], fill["slippage_cost"])
        _, info = shaped.reset()
        self.assertEqual(info["drawdown"], 0)
        self.assertEqual(info["total_fees"], 0)

    def test_v2_no_fill_and_no_future_reward_leakage(self):
        frame = bars()
        config = {"lambda_turnover": 1, "lambda_drawdown": 5}
        env = CryptoTradingEnvV2(frame, self.processor, mode="validation", episode_steps=3,
                                 reward_config=config, rebalance_threshold=.1)
        env.reset()
        env.step(5)
        _, reward, _, _, info = env.step(5)
        self.assertEqual(reward, 0)
        self.assertTrue(info["target_already_satisfied"])
        self.assertEqual((info["executed_turnover"], info["turnover_penalty"]), (0, 0))
        moved = frame.copy()
        moved.loc[self.first + 2, "open"] *= 1.2
        moved.loc[self.first + 3:, "close"] *= 2
        revised = CryptoTradingEnvV2(moved, self.processor, mode="validation", episode_steps=3,
                                     reward_config=config, rebalance_threshold=.1)
        revised.reset()
        env.reset()
        a, b = env.step(5), revised.step(5)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(a[1], b[1])
        _, _, _, _, skipped = revised.step(6)
        self.assertTrue(skipped["skipped_threshold"])
        self.assertEqual(skipped["executed_turnover"], 0)

    @unittest.skipUnless(importlib.util.find_spec("stable_baselines3"), "Install requirements/requirements-ppo.txt")
    def test_check_env_and_checkpoint_reward_metadata(self):
        from stable_baselines3.common.env_checker import check_env
        import torch

        from old_versions.bitcoin.V3.evaluate_ppo_v3 import load_v3
        from old_versions.bitcoin.V3.run_ppo_v3 import CONFIGURATIONS, configuration
        from old_versions.bitcoin.V1.train_ppo import build_model

        torch.set_num_threads(1)
        for name, (version, _, _) in CONFIGURATIONS.items():
            with self.subTest(name=name):
                cls = CryptoTradingEnvV2 if version == "v2" else CryptoTradingEnvV1
                config = configuration(name, 42)
                env = cls(bars(), self.processor, episode_steps=8, reward_config=config.reward_config)
                check_env(env, warn=True)
        config = configuration("TD1", 42)
        env = CryptoTradingEnvV2(bars(), self.processor, episode_steps=8, reward_config=config.reward_config)
        model = build_model(env, config)
        signature = {"environment_version": "v2", "environment": {"rebalance_threshold": .05},
                     "reward_configuration": config.reward_config}
        model.reward_experiment_signature = signature
        metadata = {"model_version": "ppo_v3", **signature}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.zip"
            model.save(path)
            loaded = load_v3(path, metadata, env)
            obs, _ = env.reset(seed=42)
            self.assertEqual(int(loaded.predict(obs, deterministic=True)[0]),
                             int(model.predict(obs, deterministic=True)[0]))
            different = CryptoTradingEnvV2(bars(), self.processor, episode_steps=8,
                                            reward_config={"lambda_turnover": 1})
            with self.assertRaisesRegex(ValueError, "configuration|metadata"):
                load_v3(path, metadata, different)


    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("stable_baselines3", "tensorboard")),
        "Install requirements/requirements-ppo.txt",
    )
    def test_step_logs_reconcile_to_episode_equity_without_holdout(self):
        from stable_baselines3 import PPO
        import torch

        from old_versions.bitcoin.shared.dataset_split import build_splits
        from old_versions.bitcoin.V3.evaluate_ppo_v3 import training_diagnostics
        from old_versions.bitcoin.V3.run_ppo_v3 import configuration
        from old_versions.bitcoin.V1.train_ppo import TrainingLog, train

        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = candles()
            source, splits, params, run = (root / file for file in ("source.csv", "splits", "params.json", "run"))
            rows[CACHE_FIELDS].to_csv(source, index=False)
            manifest = build_splits(source, splits)
            (splits / "test.csv").unlink()
            train_rows = manifest["partitions"]["train"]["rows"]
            FeatureProcessor().fit(rows.iloc[:train_rows]).save(params)
            config = replace(configuration("TD1", 42), total_timesteps=31, n_steps=16,
                             batch_size=8, n_epochs=1, milestones=[16, 31], validation_episode_steps=8)
            summary = train(config, run, splits=splits, parameters=params, environment={"episode_steps": 16})
            diagnostics, episodes = training_diagnostics(run, summary["actual_timesteps"])
            self.assertEqual(diagnostics["steps"], 32)
            self.assertEqual(episodes.completed.tolist(), [1, 1])
            np.testing.assert_allclose(episodes.base_return_reward, 100 * np.log(episodes.final_equity / 10_000))
            steps = pd.read_csv(run / "logs/reward_steps.csv.gz")
            np.testing.assert_allclose(steps.executed_turnover, steps.executed_notional / steps.pre_trade_equity)
            np.testing.assert_allclose(steps.shaped_reward,
                                       steps.base_return_reward - steps.turnover_penalty - steps.drawdown_penalty)
            interrupted = root / "interrupted"
            publish = TrainingLog._publish_update

            def stop_after_checkpoint(callback, **options):
                publish(callback, **options)
                if callback.num_timesteps == 16:
                    raise InterruptedError("stop at the first rollout")

            settings = dict(splits=splits, parameters=params, environment={"episode_steps": 16})
            with patch.object(TrainingLog, "_publish_update", stop_after_checkpoint):
                with self.assertRaises(InterruptedError):
                    train(config, interrupted, **settings)
            train(config, interrupted, resume=True, **settings)
            self.assertEqual(training_diagnostics(interrupted, 32)[0]["steps"], 32)
            original = PPO.load(run / "final.zip", device="cpu")
            resumed = PPO.load(interrupted / "final.zip", device="cpu")
            self.assertTrue(all(torch.equal(a, b) for a, b in
                                zip(original.policy.parameters(), resumed.policy.parameters())))


if __name__ == "__main__":
    unittest.main()

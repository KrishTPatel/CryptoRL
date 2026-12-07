import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.historical_data import HOUR
from test_trading_env_v1 import bars
from old_versions.bitcoin.V1.trading_env_v1 import CryptoTradingEnvV1
from old_versions.bitcoin.V2.trading_env_v2 import TARGETS, CryptoTradingEnvV2


class TradingEnvV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = FeatureProcessor().fit(bars())
        cls.first = cls.processor.required_candles - 1

    def make_env(self, frame=None, **kwargs):
        return CryptoTradingEnvV2(bars() if frame is None else frame, self.processor,
                                  mode=kwargs.pop("mode", "validation"), episode_steps=3, **kwargs)

    def test_all_targets_and_after_cost_allocation(self):
        env = self.make_env(rebalance_threshold=0)
        for action, target in enumerate(TARGETS):
            with self.subTest(target=target):
                first, _ = env.reset()
                self.assertEqual(first.shape, (269,))
                self.assertEqual(first.dtype, np.float32)
                self.assertEqual(first[-1], 0)
                obs, reward, _, _, info = env.step(action)
                self.assertAlmostEqual(float(obs[-1]), target)
                self.assertTrue(np.isfinite(obs).all())
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(env.observation_space.high[-1], 1)
                self.assertAlmostEqual(info["post_execution_allocation"], target, places=12)
                self.assertAlmostEqual(info["allocation_tracking_error"], 0, places=12)
                if action:
                    trade = info["trade"]
                    self.assertAlmostEqual(trade["execution_price"], 100 * 1.0005)
                    self.assertAlmostEqual(trade["fee"], trade["quantity"] * trade["execution_price"] * 0.001)
                    self.assertAlmostEqual(trade["slippage_cost"], trade["quantity"] * 0.05)
                    self.assertEqual(trade["target_allocation"], target)
                    self.assertEqual(env.trade_log[-1], trade)
                    self.assertLess(reward, 0)
                else:
                    self.assertIsNone(info["trade"])
                    self.assertTrue(info["target_already_satisfied"])
                    self.assertEqual(reward, 0)
                self.assertGreaterEqual(info["cash"], 0)
                self.assertGreaterEqual(info["btc"], 0)

    def test_rebalance_up_down_exit_and_post_cost_accounting(self):
        data = bars()
        data.loc[self.first + 1:self.first + 3, ["open", "close"]] = [[110, 105], [90, 95], [120, 120]]
        env = self.make_env(data, rebalance_threshold=0)
        _, reset = env.reset()
        last_equity = 10_000
        for i, action in enumerate((10, 4, 0), 1):
            _, reward, _, _, info = env.step(action)
            fill = info["trade"]
            self.assertEqual(fill["timestamp"], reset["timestamp"] + (i - 1) * HOUR)
            self.assertEqual(info["timestamp"], fill["timestamp"] + HOUR)
            self.assertEqual(fill["side"], "buy" if i == 1 else "sell")
            self.assertAlmostEqual(info["post_execution_allocation"], action / 10, places=12)
            self.assertAlmostEqual(info["portfolio_value"], info["cash"] + info["btc"] * info["price"])
            self.assertAlmostEqual(reward, 100 * np.log(info["portfolio_value"] / last_equity))
            last_equity = info["portfolio_value"]
            if i == 1:
                self.assertEqual(info["cash"], 0)
        self.assertEqual(info["btc"], 0)

    def test_threshold_equality_and_skip_use_next_open(self):
        boundary = self.make_env(rebalance_threshold=0.1)
        boundary.reset()
        _, _, _, _, equal = boundary.step(1)
        self.assertIsNotNone(equal["trade"])

        data = bars()
        data.loc[self.first + 2, ["open", "close"]] = [122, 100]
        env = self.make_env(data, rebalance_threshold=0.1)
        env.reset()
        env.step(5)
        obs, _, _, _, info = env.step(6)
        self.assertAlmostEqual(float(obs[-1]), 0.6)
        self.assertAlmostEqual(info["pre_execution_allocation"], 122 / 222)
        self.assertTrue(info["skipped_threshold"])
        self.assertIsNone(info["trade"])
        self.assertAlmostEqual(info["allocation_tracking_error"], 0.6 - 122 / 222)

    def test_no_zero_quantity_fill_at_satisfied_target(self):
        env = self.make_env(rebalance_threshold=0)
        env.reset()
        env.step(4)
        _, _, _, _, info = env.step(4)
        self.assertTrue(info["target_already_satisfied"])
        self.assertIsNone(info["trade"])
        self.assertEqual(len(env.trade_log), 1)

    def test_gap_terminates_without_crossing_or_future_observation(self):
        data = bars(800)
        missing = self.first + 4
        data = data.drop(index=missing)
        revised = data.copy()
        revised.loc[self.first + 2:, ["open", "close", "volume"]] *= 2
        before, after = self.make_env(data), self.make_env(revised)
        np.testing.assert_array_equal(before.reset()[0], after.reset()[0])
        np.testing.assert_array_equal(before.step(5)[0], after.step(5)[0])
        before.step(5)
        _, _, term, trunc, info = before.step(9)
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertEqual(info["trade"]["timestamp"], data.loc[missing - 1, "timestamp"])
        with self.assertRaisesRegex(RuntimeError, "Reset"):
            before.step(0)

    def test_training_seed_and_previous_target_reset(self):
        env = self.make_env(mode="train")
        first, start = env.reset(seed=123)
        env.step(3)
        second, repeat = env.reset(seed=123)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(start, repeat)
        self.assertEqual(second[-1], 0)

    @unittest.skipUnless(importlib.util.find_spec("stable_baselines3"), "Install requirements/requirements-ppo.txt")
    def test_sb3_and_checkpoint_incompatibility(self):
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
        import torch

        from old_versions.bitcoin.V2.evaluate_ppo_v2 import load_v2
        from old_versions.bitcoin.V1.train_ppo import PPOConfig, build_model

        torch.set_num_threads(1)
        new = self.make_env()
        old = CryptoTradingEnvV1(bars(), self.processor, episode_steps=3)
        check_env(new, warn=True)
        with TemporaryDirectory() as folder:
            v1, v2 = Path(folder) / "v1.zip", Path(folder) / "v2.zip"
            build_model(old, PPOConfig()).save(v1)
            build_model(new, PPOConfig(environment_version="v2")).save(v2)
            with self.assertRaises(ValueError):
                load_v2(v1, new)
            with self.assertRaisesRegex(ValueError, "schemas"):
                load_v2(v1)
            with self.assertRaises(ValueError):
                PPO.load(v2, env=old)
            loaded = load_v2(v2, new)
            obs, _ = new.reset()
            actions = [int(loaded.predict(obs, deterministic=True)[0]) for _ in range(2)]
            self.assertEqual(actions[0], actions[1])
            self.assertTrue(new.action_space.contains(actions[0]))


if __name__ == "__main__":
    unittest.main()

import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from old_versions.bitcoin.shared.dataset_split import build_splits
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.historical_data import CACHE_FIELDS, HOUR
from old_versions.bitcoin.shared.random_agent import run_random_episode
from old_versions.bitcoin.shared.trading_env import CryptoTradingEnv
from old_versions.bitcoin.V1.trading_env_v1 import BUY, HOLD, SELL, CryptoTradingEnvV1


def bars(count=500):
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=count, freq="h", tz="UTC"),
        "open": 100.0,
        "close": 100.0,
        "volume": 10.0,
    })


class TradingEnvV1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = FeatureProcessor().fit(bars())
        cls.first = cls.processor.required_candles - 1

    def make_env(self, frame=None, **kwargs):
        return CryptoTradingEnvV1(bars() if frame is None else frame, self.processor, **kwargs)

    @unittest.skipUnless(importlib.util.find_spec("stable_baselines3"), "Install requirements/requirements-ppo.txt")
    def test_stable_baselines3_check_env(self):
        from stable_baselines3.common.env_checker import check_env

        check_env(self.make_env(episode_steps=5), warn=True)

    def test_observation_order_dtype_bounds_and_initial_balances(self):
        frame = bars()
        frame["close"] += np.linspace(0, 5, len(frame))
        env = self.make_env(frame, mode="validation", episode_steps=1)
        obs, info = env.reset()
        _, windows = self.processor.observations(frame)
        self.assertEqual(env.action_space.n, 3)
        self.assertEqual(obs.shape, (269,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.isfinite(obs).all())
        self.assertTrue(env.observation_space.contains(obs))
        np.testing.assert_array_equal(obs[:264], windows[0].ravel())
        np.testing.assert_array_equal(obs[-5:], [1, 0, 0, 0, HOLD])
        self.assertEqual((info["cash"], info["btc"], info["portfolio_value"]), (10_000, 0, 10_000))

    def test_buy_hold_sell_ledger_fees_slippage_and_exact_rewards(self):
        frame = bars()
        frame.loc[self.first + 1, ["open", "close"]] = [110, 114]
        frame.loc[self.first + 2, ["open", "close"]] = [115, 112]
        frame.loc[self.first + 3, ["open", "close"]] = [108, 106]
        env = self.make_env(frame, mode="validation", episode_steps=3)
        _, reset = env.reset()
        obs, reward, ended, cutoff, buy = env.step(BUY)
        quantity = 2500 / 1.001 / (110 * 1.0005)
        first_value = 7500 + quantity * 114
        self.assertEqual((ended, cutoff), (False, False))
        self.assertAlmostEqual(buy["btc"], quantity)
        self.assertEqual(buy["cash"], 7500)
        self.assertAlmostEqual(buy["portfolio_value"], first_value)
        self.assertAlmostEqual(reward, 100 * math.log(first_value / 10_000))
        self.assertEqual(obs[-1], BUY)
        buy_trade = buy["trade"]
        self.assertEqual(buy_trade["timestamp"], reset["timestamp"])
        self.assertEqual(buy_trade["mark_timestamp"], reset["timestamp"] + HOUR)
        self.assertAlmostEqual(buy_trade["execution_price"], 110 * 1.0005)
        self.assertAlmostEqual(buy_trade["fee"], 2500 / 1.001 * 0.001)
        self.assertAlmostEqual(buy_trade["equity_at_open"], 7500 + quantity * 110)
        self.assertAlmostEqual(buy_trade["slippage_cost"], quantity * 110 * 0.0005)

        obs, reward, _, _, hold = env.step(HOLD)
        second_value = 7500 + quantity * 112
        self.assertIsNone(hold["trade"])
        self.assertAlmostEqual(reward, 100 * math.log(second_value / first_value))
        self.assertEqual(obs[-1], HOLD)

        obs, reward, ended, cutoff, sell = env.step(SELL)
        sold = quantity * 0.25
        price = 108 * 0.9995
        fee = sold * price * 0.001
        cash = 7500 + sold * price - fee
        final_value = cash + (quantity - sold) * 106
        self.assertEqual((ended, cutoff), (False, True))
        self.assertAlmostEqual(sell["cash"], cash)
        self.assertAlmostEqual(sell["btc"], quantity - sold)
        self.assertAlmostEqual(sell["portfolio_value"], final_value)
        self.assertAlmostEqual(reward, 100 * math.log(final_value / second_value))
        self.assertAlmostEqual(sell["total_fees"], buy_trade["fee"] + fee)
        self.assertAlmostEqual(sell["trade"]["execution_price"], price)
        self.assertAlmostEqual(sell["trade"]["fee"], fee)
        self.assertAlmostEqual(sell["trade"]["quantity"], sold)
        self.assertEqual(obs[-1], SELL)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual([trade["side"] for trade in env.trade_log], ["buy", "sell"])
        sell["trade"]["fee"] = -1
        self.assertGreater(env.trade_log[-1]["fee"], 0)

    def test_zero_holdings_and_insufficient_cash_are_no_ops(self):
        env = self.make_env(mode="validation", episode_steps=5, transaction_fraction=1)
        env.reset()
        _, reward, _, _, info = env.step(SELL)
        self.assertEqual(reward, 0)
        self.assertIsNone(info["trade"])
        self.assertEqual(info["btc"], 0)
        _, _, _, _, info = env.step(BUY)
        self.assertEqual(info["cash"], 0)
        _, reward, _, _, info = env.step(BUY)
        self.assertIsNone(info["trade"])
        self.assertEqual(info["cash"], 0)
        self.assertEqual(reward, 0)
        _, _, _, _, info = env.step(SELL)
        self.assertEqual(info["btc"], 0)
        self.assertGreater(info["cash"], 0)
        _, _, _, _, info = env.step(SELL)
        self.assertIsNone(info["trade"])
        self.assertEqual(len(env.trade_log), 2)

    def test_accounting_in_rising_falling_and_constant_markets(self):
        for close in (150, 50, 100):
            with self.subTest(close=close):
                frame = bars()
                frame.loc[self.first + 1, "close"] = close
                env = self.make_env(frame, mode="validation", episode_steps=1, fee=0, slippage=0)
                env.reset()
                _, reward, _, _, info = env.step(BUY)
                value = 7500 + 25 * close
                self.assertAlmostEqual(info["portfolio_value"], value)
                self.assertAlmostEqual(reward, 100 * math.log(value / 10_000))
                self.assertEqual(info["total_fees"], 0)

    def test_max_drawdown_survives_equity_recovery(self):
        frame = bars()
        frame.loc[self.first + 1:self.first + 4, "close"] = [110, 80, 100, 120]
        env = self.make_env(frame, mode="validation", episode_steps=4, fee=0, slippage=0)
        env.reset()
        drawdowns, maxima = [], []
        for action in (BUY, HOLD, HOLD, HOLD):
            _, _, _, _, info = env.step(action)
            drawdowns.append(info["drawdown"])
            maxima.append(info["max_drawdown"])
        worst = 1 - 9500 / 10250
        np.testing.assert_allclose(drawdowns, [0, worst, 1 - 10000 / 10250, 0])
        np.testing.assert_allclose(maxima, [0, worst, worst, worst])
        self.assertEqual(info["peak_portfolio_value"], 10500)

    def test_data_end_terminates_and_post_end_step_cannot_mutate_state(self):
        frame = bars(self.first + 3)
        env = self.make_env(frame, mode="validation", episode_steps=2)
        env.reset()
        _, _, ended, cutoff, _ = env.step(BUY)
        self.assertFalse(ended or cutoff)
        _, _, ended, cutoff, info = env.step(HOLD)
        self.assertEqual((ended, cutoff), (True, False))
        with self.assertRaisesRegex(RuntimeError, "Reset"):
            env.step(SELL)
        self.assertEqual(env.btc, info["btc"])
        self.assertEqual(len(env.trade_log), 1)
        obs, info = env.reset()
        np.testing.assert_array_equal(obs[-5:], [1, 0, 0, 0, 0])
        self.assertEqual(info["total_fees"], 0)
        self.assertEqual(env.trade_log, ())

    def test_gap_or_invalid_open_ends_segment_without_a_cross_gap_fill(self):
        for invalid_open in (False, True):
            with self.subTest(invalid_open=invalid_open):
                frame = bars(800)
                bad_index = self.first + 4
                if invalid_open:
                    frame.loc[bad_index, "open"] = np.nan
                else:
                    frame = frame.drop(index=bad_index)
                env = self.make_env(frame, mode="validation", episode_steps=3)
                env.reset()
                env.step(HOLD)
                env.step(HOLD)
                _, _, ended, cutoff, info = env.step(BUY)
                self.assertEqual((ended, cutoff), (True, False))
                self.assertEqual(info["trade"]["timestamp"], frame.loc[bad_index - 1, "timestamp"])
                self.assertEqual(info["timestamp"], info["trade"]["timestamp"] + HOUR)
                with self.assertRaisesRegex(ValueError, "eligible"):
                    env.reset(options={"start_time": frame.loc[bad_index - 1, "timestamp"]})

    def test_training_starts_are_seeded_and_validation_is_fixed(self):
        training = self.make_env(episode_steps=20)
        first = [training.reset(seed=123)[1]["timestamp"]]
        first.extend(training.reset()[1]["timestamp"] for _ in range(7))
        second = [training.reset(seed=123)[1]["timestamp"]]
        second.extend(training.reset()[1]["timestamp"] for _ in range(7))
        self.assertEqual(first, second)
        self.assertGreater(len(set(first)), 1)
        validation = self.make_env(mode="validation", episode_steps=20)
        self.assertEqual(validation.reset(seed=1)[1], validation.reset(seed=2)[1])

    def test_no_future_market_leakage_before_execution(self):
        frame = bars()
        changed = frame.copy()
        changed.loc[self.first + 2:, ["open", "close", "volume"]] *= 2
        old = self.make_env(frame, mode="validation", episode_steps=3)
        new = self.make_env(changed, mode="validation", episode_steps=3)
        np.testing.assert_array_equal(old.reset()[0], new.reset()[0])
        first_old, reward_old, _, _, _ = old.step(BUY)
        first_new, reward_new, _, _, _ = new.step(BUY)
        np.testing.assert_array_equal(first_old, first_new)
        self.assertEqual(reward_old, reward_new)
        self.assertNotEqual(old.step(HOLD)[1], new.step(HOLD)[1])

    def test_factory_and_baseline_need_no_holdout_file(self):
        frame = bars(1800).assign(high=100.0, low=100.0, trades=1, source="archive")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, directory, params = root / "source.csv", root / "splits", root / "params.json"
            frame[CACHE_FIELDS].to_csv(source, index=False)
            build_splits(source, directory)
            (directory / "test.csv").unlink()
            self.processor.save(params)
            with self.assertRaisesRegex(ValueError, "Mode"):
                CryptoTradingEnvV1.from_split("test", directory=directory, parameters=params)
            for mode in ("train", "validation"):
                env = CryptoTradingEnvV1.from_split(
                    mode, directory=directory, parameters=params, episode_steps=15
                )
                initial, steps = run_random_episode(env, seed=24)
                self.assertEqual((initial, steps), run_random_episode(env, seed=24))
                self.assertEqual(len(steps), 15)
                self.assertTrue({0, 1, 2}.issuperset(step["action"] for step in steps))
        _, legacy_steps = run_random_episode(CryptoTradingEnv(np.array([100.0, 101.0])), seed=24)
        self.assertEqual(len(legacy_steps), 1)

    def test_invalid_configuration_and_actions(self):
        for kwargs in ({"episode_steps": 0}, {"fee": -1}, {"slippage": 1},
                       {"transaction_fraction": 1.01}, {"initial_cash": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.make_env(**kwargs)
        with self.assertRaisesRegex(ValueError, "No contiguous"):
            self.make_env(episode_steps=1000)
        env = self.make_env(mode="validation", episode_steps=2)
        env.reset()
        with self.assertRaisesRegex(ValueError, "Invalid action"):
            env.step(3)
        self.assertEqual(env.cash, 10_000)
        self.assertEqual(env.trade_log, ())


if __name__ == "__main__":
    unittest.main()

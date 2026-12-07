from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from cryptorl.paths import FROZEN
from cryptorl.v7.data import BAR, bounds, cutoff, folds, normalize
from cryptorl.v7.environment import Reward, TradingV7, features, fit
from cryptorl.v7.evaluate import metrics, replay
from old_versions.bitcoin.phase11.implementation.protocol import digest, read, validate


def candles(rows=1200):
    times = pd.date_range("2024-01-01", periods=rows, freq=BAR, tz="UTC")
    prices = 100_000 + np.sin(np.arange(rows)/17)*1000 + np.arange(rows)*2
    return pd.DataFrame({"timestamp": times, "open": prices, "high": prices+20,
                         "low": prices-20, "close": prices+10, "volume": 1+np.arange(rows)%7})


class FiveMinuteTests(TestCase):
    def test_consecutive_actions_and_gap_safe_scheduling(self):
        data = candles().drop(index=600).reset_index(drop=True)
        env = TradingV7(data, fit(data), steps=8)
        self.assertFalse(any(i < 600 <= i+env.steps for i in env.starts))
        obs, initial = env.reset()
        self.assertEqual(obs.shape, (269,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(env.observation_space.contains(obs))
        _, _, _, _, first = env.step(1)
        _, _, _, _, second = env.step(1)
        self.assertEqual(first["decision_at"], initial["timestamp"])
        self.assertEqual(first["fill"]["execution_at"], first["decision_at"])
        self.assertEqual(pd.Timestamp(second["decision_at"])-pd.Timestamp(first["decision_at"]), BAR)
        self.assertEqual((first["fill"]["side"], second["fill"]["side"]), ("buy", "buy"))
        _, _, _, _, sale1 = env.step(2)
        _, _, _, _, sale2 = env.step(2)
        self.assertAlmostEqual(sale2["btc"], sale1["btc"]*.75)
        for i in range(4):
            _, _, terminated, truncated, row = env.step(0)
            self.assertIsNone(row["fill"])
            self.assertEqual(row["hold_streak"], i+1)
            self.assertFalse(terminated)
            self.assertEqual(truncated, i == 3)

    def test_reward_has_no_accounting_effect(self):
        data = candles()
        params = fit(data)
        control = TradingV7(data, params, steps=4)
        shaped = TradingV7(data, params, steps=4, reward=Reward(.5, .1, 1, .2))
        control.reset()
        shaped.reset()
        for action in (2, 1, 0, 2):
            _, base, _, _, plain = control.step(action)
            _, score, _, _, charged = shaped.step(action)
            self.assertEqual(plain["equity"], charged["equity"])
            parts = charged["reward_parts"]
            self.assertAlmostEqual(score, base-parts["turnover"]-parts["frequency"]-parts["drawdown"]-parts["loss"])
            self.assertEqual(parts["frequency"], .1 if charged["fill"] else 0.)
            if action == 1:
                f = charged["fill"]
                self.assertAlmostEqual(charged["cash"], 7500)
                self.assertAlmostEqual(f["price"], f["reference_open"]*1.0005)
                self.assertAlmostEqual(f["notional"]+f["fee"], 2500)
            if action == 0:
                self.assertNotEqual(base, 0.)
                self.assertEqual(parts["turnover"], 0.)

    def test_train_only_frozen_normalization_is_causal(self):
        frame = candles()
        training, validation, _ = next(folds(frame, frame.timestamp.iloc[0], frame.timestamp.iloc[-1]+BAR))
        params = fit(training)
        self.assertLessEqual(pd.Timestamp(params["last_fit_available_at"]), validation.timestamp.min())
        altered = frame.copy()
        altered.loc[800:, ["open","high","low","close"]] *= 1.5
        pd.testing.assert_frame_equal(features(frame).loc[:frame.timestamp.iloc[799]],
                                      features(altered).loc[:frame.timestamp.iloc[799]])
        base, _ = TradingV7(frame, params, steps=5).reset()
        changed, _ = TradingV7(altered, params, steps=5).reset()
        np.testing.assert_array_equal(base, changed)
        self.assertTrue(np.isfinite(base).all())

    def test_duplicate_checks_and_reserved_boundaries(self):
        frame = candles(10)
        start, end = frame.timestamp.iloc[0], frame.timestamp.iloc[-1]+BAR
        combined = pd.concat((frame.drop(index=3), frame.iloc[:1]))
        cleaned, summary = normalize(combined, start, end)
        self.assertEqual((len(cleaned), summary["missing"], summary["duplicates"], summary["segments"]), (9, 1, 1, 2))
        folds_seen = list(folds(frame, start, end))
        self.assertEqual(len(folds_seen), 3)
        for train, val, _ in folds_seen:
            self.assertLess(train.timestamp.max(), val.timestamp.min())
        with self.assertRaises(ValueError):
            bounds(cutoff()-BAR, cutoff()+BAR)
        frame.loc[0,"timestamp"] = cutoff()
        with self.assertRaises(ValueError):
            normalize(frame, start, end)

    def test_replay_diagnostics_and_frozen_artifacts(self):
        protocol = read(FROZEN / "evaluation_protocol.json")
        validate(protocol)
        self.assertEqual(digest(FROZEN / "evaluation_protocol.json"), (FROZEN / "protocol.sha256").read_text().strip())
        native = Path.read_bytes

        def guarded(path):
            self.assertNotEqual(path.name, "test.csv")
            return native(path)

        with patch.object(Path, "read_bytes", guarded):
            for model in protocol["models"]:
                for key in ("checkpoint", "metadata", "normalizer"):
                    self.assertEqual(digest(FROZEN / model[key]), model[key+"_sha256"])
        frame = candles()
        env = TradingV7(frame, fit(frame), steps=4)
        hold = replay(env, lambda *_: (0, [1.,0.,0.], .25), int(env.starts[0]))
        self.assertEqual(hold["metrics"]["net_return"], 0)
        self.assertEqual(hold["metrics"]["hold_streak_distribution"], {4: 1})
        self.assertIn("permanent_cash", metrics(hold["steps"])["degeneracy"])

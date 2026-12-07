import json
from dataclasses import replace
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.dataset_split import build_splits, load_training_partition
from old_versions.bitcoin.shared.historical_data import CACHE_FIELDS
from old_versions.bitcoin.shared.multitimeframe import CONFIGS, MultiTimeframe, aggregate, fit_bundle
from test_ppo import candles
from old_versions.bitcoin.V4.trading_env_v4 import CryptoTradingEnvV4


class MultiTimeframeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = candles(2600)
        cls.bundle = fit_bundle(cls.rows.iloc[:1000], FeatureProcessor().fit(cls.rows.iloc[:1000]))

    def test_utc_aggregation_rejects_gaps_and_incomplete_buckets(self):
        data = self.rows.iloc[:50]
        bars = aggregate(data.drop(index=26), 24)
        self.assertEqual(len(bars), 1)
        first = bars.iloc[0]
        initial = data.iloc[:24]
        self.assertEqual(first.open, initial.open.iloc[0])
        self.assertEqual(first.high, initial.high.max())
        self.assertEqual(first.low, initial.low.min())
        self.assertEqual(first.close, initial.close.iloc[-1])
        self.assertEqual(first.volume, initial.volume.sum())
        self.assertEqual(len(aggregate(data, 4, as_of=data.timestamp.iloc[7])), 1)
        self.assertEqual(len(aggregate(data, 4, as_of=data.timestamp.iloc[8])), 2)
        self.assertEqual(len(aggregate(data, 24, as_of=data.timestamp.iloc[23])), 0)
        self.assertEqual(len(aggregate(data, 24, as_of=data.timestamp.iloc[24])), 1)

    def test_dimensions_order_common_eligibility_and_reward(self):
        expected = {"Control": 269, "MT1": 389, "MT2": 294, "MT3": 414}
        starts, times = [], []
        for name in CONFIGS:
            proc = MultiTimeframe(self.bundle, name, common=True)
            avail, values = proc.observations(self.rows)
            times.append(avail)
            env = CryptoTradingEnvV4(self.rows, proc, mode="validation", episode_steps=720,
                                     decision_hours=12, reward_config={"lambda_turnover": 1.})
            starts.append(env.evaluation_starts())
            obs, _ = env.reset()
            self.assertEqual(obs.shape, (expected[name],))
            self.assertTrue(np.isfinite(obs).all())
            self.assertEqual([spec["hours"] for spec in proc.schema], list(CONFIGS[name]))
            _, reward, _, _, info = env.step(1)
            self.assertEqual(sum(row["trade"] is not None for row in info["hourly"]), 1)
            self.assertAlmostEqual(reward, sum(row["shaped_reward"] * .99 ** i
                                               for i, row in enumerate(info["hourly"])))
        self.assertTrue(all(s == starts[0] for s in starts))
        self.assertTrue(all(index.equals(times[0]) for index in times))

    def test_future_changes_and_live_format_do_not_change_past(self):
        cutoff = self.rows.timestamp.iloc[1812]
        revised = self.rows.copy()
        revised.loc[1812:, ["open", "high", "low", "close", "volume"]] *= 3
        live = self.rows.assign(timestamp=self.rows.timestamp.map(lambda t: int(t.timestamp())))
        proc = MultiTimeframe(self.bundle)
        a_times, a = proc.observations(self.rows)
        b_times, b = proc.observations(revised)
        np.testing.assert_array_equal(a[a_times <= cutoff], b[b_times <= cutoff])
        _, latest = proc.latest(live, as_of=cutoff)
        np.testing.assert_array_equal(latest, a[a_times.get_loc(cutoff)])

    def test_higher_timeframes_only_change_at_close_and_expire_after_gap(self):
        proc = MultiTimeframe(self.bundle)
        times, values = proc.observations(self.rows)
        i = times.get_loc(pd.Timestamp("2024-02-01T00:00Z"))
        np.testing.assert_array_equal(values[i, 384:], values[i + 23, 384:])
        np.testing.assert_array_equal(values[i, 264:384], values[i + 3, 264:384])
        self.assertFalse(np.array_equal(values[i, 264:384], values[i + 4, 264:384]))
        missing = self.rows.drop(index=745)
        timestamps, _ = proc.observations(missing)
        self.assertNotIn(self.rows.timestamp.iloc[745] + pd.Timedelta(hours=24), timestamps)

    def test_training_context_and_normalizer_are_frozen(self):
        source = self.rows.iloc[:1000]
        evaluation = self.rows.iloc[1000:]
        proc = MultiTimeframe(self.bundle, context=source)
        times, values = proc.observations(evaluation)
        self.assertTrue((times > evaluation.timestamp.iloc[0]).all())
        for item in self.bundle["timeframes"].values():
            self.assertLessEqual(pd.Timestamp(item["last_fit_available_at"]), evaluation.timestamp.iloc[0])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "parameters.json"
            path.write_text(json.dumps(self.bundle))
            loaded = MultiTimeframe.load(path, "MT3", context=source)
            np.testing.assert_array_equal(loaded.observations(evaluation)[1], values)
        with self.assertRaisesRegex(ValueError, "precede"):
            MultiTimeframe(self.bundle, context=evaluation).observations(source)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("stable_baselines3", "tensorboard")),
                         "Install requirements/requirements-ppo.txt")
    def test_v5_checkpoint_schema_and_resume_without_holdout(self):
        from stable_baselines3 import PPO
        import torch

        from old_versions.bitcoin.V5.run_ppo_v5 import config_for_v5, load_model
        from old_versions.bitcoin.V1.train_ppo import TrainingLog, _write_json, train

        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, splits, parameters = root / "source.csv", root / "splits", root / "params.json"
            self.rows[CACHE_FIELDS].to_csv(source, index=False)
            build_splits(source, splits)
            (splits / "test.csv").unlink()
            history = load_training_partition(splits)
            _write_json(parameters, fit_bundle(history, FeatureProcessor().fit(history)))
            config = replace(config_for_v5(42), total_timesteps=32, n_steps=16, batch_size=8,
                             n_epochs=1, milestones=[16, 32], validation_episode_steps=48)
            kwargs = dict(splits=splits, parameters=parameters, environment={"episode_steps": 48},
                          feature_processor_factory=lambda path, mode, train: MultiTimeframe.load(
                              path, "MT3", common=True, context=train if mode == "validation" else None))
            original, resumed = root / "full", root / "resumed"
            train(config, original, **kwargs)
            publish = TrainingLog._publish_update

            def interrupt(callback, **options):
                publish(callback, **options)
                if callback.num_timesteps == 16:
                    raise InterruptedError

            with patch.object(TrainingLog, "_publish_update", interrupt):
                with self.assertRaises(InterruptedError):
                    train(config, resumed, **kwargs)
            self.assertEqual(train(config, resumed, resume=True, **kwargs)["simulated_market_hours"], 384)
            a = PPO.load(original / "final.zip")
            b = PPO.load(resumed / "final.zip")
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.policy.parameters(), b.policy.parameters())))
            processor = MultiTimeframe.load(parameters, "MT2", common=True)
            env = CryptoTradingEnvV4(self.rows, processor, episode_steps=48, decision_hours=12)
            with self.assertRaises(ValueError):
                load_model(original, "final", env, processor)


if __name__ == "__main__":
    unittest.main()

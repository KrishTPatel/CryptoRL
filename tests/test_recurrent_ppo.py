from dataclasses import replace
import gzip
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from old_versions.bitcoin.shared.dataset_split import build_splits
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.historical_data import CACHE_FIELDS
from old_versions.bitcoin.shared.recurrent_inference import RecurrentInference, sequence
from test_ppo import candles
from old_versions.bitcoin.V4.trading_env_v4 import CryptoTradingEnvV4


@unittest.skipUnless(importlib.util.find_spec("sb3_contrib"), "Install requirements/requirements-recurrent.txt")
class RecurrentTests(unittest.TestCase):
    def make_policy(self):
        import torch
        from old_versions.bitcoin.V6.run_ppo_v6 import configuration
        from old_versions.bitcoin.V1.train_ppo import build_model

        torch.set_num_threads(1)
        data = candles(900)
        env = CryptoTradingEnvV4(data, FeatureProcessor().fit(data.iloc[:500]), mode="validation",
                                 episode_steps=120, decision_hours=12)
        return build_model(env, configuration("R1", 42)), env

    def test_sequence_state_masks_and_independent_slots(self):
        policy, env = self.make_policy()
        first, _ = env.reset()
        second, _, _, _, _ = env.step(1)
        third, _, _, _, _ = env.step(0)
        x = RecurrentInference(policy)
        x.predict(first, [True])
        initial = tuple(row.copy() for row in x.state)
        x.predict(second, [False])
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(initial, x.state)))
        x.predict(first, [True])
        np.testing.assert_array_equal(x.state, initial)
        self.assertEqual(x.state[0].shape, (1, 1, 32))

        combined = RecurrentInference(policy)
        left, right = RecurrentInference(policy), RecurrentInference(policy)
        for a, b, reset_a, reset_b in ((first, third, True, True), (second, first, False, True),
                                        (third, second, False, False)):
            vector = combined.predict(np.stack([a, b]), [reset_a, reset_b])
            np.testing.assert_array_equal(vector, [left.predict(a, [reset_a]), right.predict(b, [reset_b])])
            for actual, expected_left, expected_right in zip(combined.state, left.state, right.state):
                np.testing.assert_allclose(actual[:, :1], expected_left, atol=1e-6)
                np.testing.assert_allclose(actual[:, 1:], expected_right, atol=1e-6)

    def test_replay_is_episode_local_and_causal(self):
        from old_versions.bitcoin.V6.evaluate_ppo_v6 import write_trace
        from old_versions.bitcoin.V6.run_ppo_v6 import episode

        policy, env = self.make_policy()
        start = env.evaluation_starts()[0]
        first = episode(env, policy, start)
        episode(env, policy, start, reset_every=1)
        self.assertEqual(first, episode(env, policy, start))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "replay.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                write_trace(stream, "standard", 0, *first)
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                record = json.loads(stream.readline())
            self.assertEqual(len(record["hours"]), 120)
            self.assertEqual(len(record["decisions"]), 10)
            self.assertAlmostEqual(record["hours"][-1]["portfolio_value"], first[1][-1]["portfolio_value"])
        data = candles(900)
        changed = data.copy()
        changed.loc[220:, ["open", "close", "volume"]] *= 2
        proc = FeatureProcessor().fit(data.iloc[:205])
        streams = [CryptoTradingEnvV4(frame, proc, mode="validation", episode_steps=120, decision_hours=12)
                   for frame in (data, changed)]
        for market in streams:
            market.reset()
        first_obs = [market.reset()[0] for market in streams]
        second_obs = [market.step(0)[0] for market in streams]
        np.testing.assert_array_equal(*first_obs)
        np.testing.assert_array_equal(*second_obs)

    def test_checkpoint_resume_matches_uninterrupted_and_holdout_is_unneeded(self):
        import torch
        from old_versions.bitcoin.V6.run_ppo_v6 import configuration, load_model
        from old_versions.bitcoin.V1.train_ppo import TrainingLog, train
        from sb3_contrib import RecurrentPPO

        with TemporaryDirectory() as folder:
            root = Path(folder)
            rows = candles(2300)
            source, splits, params = root / "snapshot.csv", root / "splits", root / "params.json"
            rows[CACHE_FIELDS].to_csv(source, index=False)
            spec = build_splits(source, splits)
            (splits / "test.csv").unlink()
            FeatureProcessor().fit(rows.iloc[:spec["partitions"]["train"]["rows"]]).save(params)
            config = replace(configuration("R1", 42), n_steps=16, batch_size=8, n_epochs=1,
                             total_timesteps=32, milestones=[16, 32], validation_episode_steps=120)
            parameters = dict(splits=splits, parameters=params, environment={"episode_steps": 60})
            original, resumed = root / "original", root / "resumed"
            train(config, original, **parameters)
            publish = TrainingLog._publish_update

            def interrupt(callback, **kwargs):
                publish(callback, **kwargs)
                if callback.num_timesteps == 16:
                    raise InterruptedError

            with patch.object(TrainingLog, "_publish_update", interrupt):
                with self.assertRaises(InterruptedError):
                    train(config, resumed, **parameters)
            checkpoint = RecurrentPPO.load(resumed / "checkpoints/step_00000016.zip")
            self.assertEqual(checkpoint.experiment_resume_state["env"]["_steps"], 12)
            self.assertTrue(all(torch.isfinite(t).all()
                                for pair in checkpoint.experiment_resume_state["recurrent"] for t in pair))
            self.assertEqual(train(config, resumed, resume=True, **parameters)["simulated_market_hours"], 384)
            a, b = [load_model(path, "R1") for path in (original, resumed)]
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.policy.parameters(), b.policy.parameters())))
            _, env = self.make_policy()
            inputs = [env.reset()[0], env.step(0)[0], env.step(1)[0]]
            left, right = sequence(a, inputs), sequence(b, inputs)
            self.assertEqual(left[0], right[0])
            np.testing.assert_array_equal(left[1], right[1])
            with self.assertRaisesRegex(ValueError, "architecture"):
                load_model(original, "R2")


if __name__ == "__main__":
    unittest.main()

from dataclasses import replace
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from old_versions.bitcoin.shared.dataset_split import build_splits
from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.shared.historical_data import CACHE_FIELDS, HOUR
from old_versions.bitcoin.shared.phase5_validation import advanced_metrics, benchmark_signals, coverage, target_episode
from test_ppo import candles
from old_versions.bitcoin.V1.trading_env_v1 import HOLD, CryptoTradingEnvV1


HAS_PPO = all(importlib.util.find_spec(name) for name in ("stable_baselines3", "tensorboard"))


class EvaluationTests(unittest.TestCase):
    def test_target_allocation_uses_shared_open_accounting_on_buy_and_sell(self):
        data = candles(500)
        processor = FeatureProcessor().fit(data)
        env = CryptoTradingEnvV1(data, processor, mode="validation", episode_steps=4)
        env.reset()
        for target in (0.25, 0.75, 0.5, 0.0):
            _, _, _, _, info = env.step_target(target)
            fill = info["trade"]
            exposure = info["btc"] * fill["reference_open"] / fill["equity_at_open"]
            self.assertAlmostEqual(exposure, target, places=12)
            self.assertAlmostEqual(fill["fee"], fill["quantity"] * fill["execution_price"] * env.fee)
            self.assertGreaterEqual(info["cash"], 0)
            self.assertGreaterEqual(info["btc"], 0)

    def test_metric_formulas_and_cost_sensitivity(self):
        data = candles(500).assign(open=100.0, close=100.0)
        processor = FeatureProcessor().fit(data)
        metrics = []
        for fee, slippage in ((0, 0), (0.002, 0.001)):
            env = CryptoTradingEnvV1(data, processor, mode="validation",
                                     episode_steps=4, fee=fee, slippage=slippage)
            start = env.evaluation_starts()[0]
            initial, steps = target_episode(env, start, lambda _, i: 1 if i == 0 else None)
            self.assertEqual([row["action"] for row in steps[1:]], [HOLD] * 3)
            result = advanced_metrics(initial, steps)
            equity = [initial["portfolio_value"], *[row["portfolio_value"] for row in steps]]
            change = np.asarray(equity[1:]) / np.asarray(equity[:-1]) - 1
            self.assertAlmostEqual(result["annualized_volatility"], change.std() * np.sqrt(8760))
            self.assertEqual(result["trades_per_day"], 6)
            self.assertAlmostEqual(result["hold_share"], 0.75)
            metrics.append(result)
        self.assertIsNone(metrics[0]["sharpe"])
        self.assertIsNone(metrics[0]["sortino"])
        self.assertEqual(metrics[0]["return"], 0)
        self.assertLess(metrics[1]["return"], 0)
        self.assertGreater(metrics[1]["total_cost"], 0)

    def test_coverage_and_causal_signals(self):
        data = candles(1500).drop(index=750)
        processor = FeatureProcessor().fit(data)
        envs = {hours: CryptoTradingEnvV1(data, processor, mode="validation", episode_steps=hours)
                for hours in (120, 240)}
        result = coverage(data, processor, envs)
        self.assertEqual(len(result["segments"]), 2)
        self.assertEqual(len(result["missing_candles_utc"]), 1)
        self.assertEqual(result["observation_windows"], len(data) - 2 * (processor.required_candles - 1))
        self.assertTrue(result["cross_length_overlaps"])
        for hours, env in envs.items():
            for a, b in zip(env.evaluation_starts(), env.evaluation_starts()[1:]):
                self.assertGreaterEqual(b - a, (hours + processor.required_candles) * HOUR)
        prefix = data.iloc[:600]
        boundary = prefix["timestamp"].iloc[-1] + HOUR
        changed = data.copy()
        changed.iloc[600:, changed.columns.get_loc("close")] *= 3
        self.assertTrue(benchmark_signals(prefix).equals(benchmark_signals(changed).loc[:boundary]))


@unittest.skipUnless(HAS_PPO, "Install requirements/requirements-ppo.txt")
class ExperimentTests(unittest.TestCase):
    def test_seed_configuration_and_resume_matches_uninterrupted_training(self):
        from stable_baselines3 import PPO
        import torch

        from old_versions.bitcoin.V1.run_ppo_experiments import BUDGETS, experiment_config
        from old_versions.bitcoin.V1.train_ppo import TrainingLog, build_model, train

        torch.set_num_threads(1)
        config = experiment_config(42)
        self.assertEqual(tuple(config.milestones), BUDGETS)
        self.assertEqual(config.validation_episode_steps, 720)
        self.assertEqual({key for key, value in vars(config).items()
                          if value != vars(experiment_config(123))[key]}, {"seed"})
        data = candles()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, split = root / "source.csv", root / "splits"
            data[CACHE_FIELDS].to_csv(source, index=False)
            manifest = build_splits(source, split)
            (split / "test.csv").unlink()
            processor = FeatureProcessor().fit(data.iloc[:manifest["partitions"]["train"]["rows"]])
            params = root / "normalizer.json"
            processor.save(params)
            env = CryptoTradingEnvV1(data, processor, episode_steps=16)
            a = build_model(env, config)
            b = build_model(env, experiment_config(123))
            self.assertTrue(any(not torch.equal(x, y) for x, y in zip(a.policy.parameters(), b.policy.parameters())))
            small = replace(config, total_timesteps=60, n_steps=32, batch_size=16, n_epochs=1,
                            checkpoint_every=32, validation_every=32, validation_episode_steps=16,
                            milestones=[32, 60])
            kwargs = dict(splits=split, parameters=params, environment={"episode_steps": 17})
            full, restarted = root / "full", root / "restart"
            train(small, full, **kwargs)
            publish = TrainingLog._publish_update

            def interrupt_after_checkpoint(callback, **options):
                publish(callback, **options)
                if callback.num_timesteps == 32:
                    raise InterruptedError("simulated interruption")

            with patch.object(TrainingLog, "_publish_update", interrupt_after_checkpoint):
                with self.assertRaises(InterruptedError):
                    train(small, restarted, **kwargs)
            self.assertTrue((restarted / "checkpoints/step_00000032.zip").exists())
            summary = train(small, restarted, resume=True, **kwargs)
            self.assertEqual(summary["actual_timesteps"], 64)
            models = [PPO.load(path / "final.zip", device="cpu") for path in (full, restarted)]
            for x, y in zip(models[0].policy.parameters(), models[1].policy.parameters()):
                self.assertTrue(torch.equal(x, y))


if __name__ == "__main__":
    unittest.main()

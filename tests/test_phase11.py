from copy import deepcopy
import gzip
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from old_versions.bitcoin.shared.feature_processor import FeatureProcessor
from old_versions.bitcoin.phase11.implementation.dashboard_data import discover, elapsed_mean, replay_records
from old_versions.bitcoin.phase11.implementation.final_evaluation import authorized_run, check_model, evaluate
from old_versions.bitcoin.phase11.implementation.prepare import combined_training
from old_versions.bitcoin.phase11.implementation.protocol import ROOT, SEAL, digest, read, rules, validate
from test_ppo import candles


class Phase11Tests(unittest.TestCase):
    def test_authorization_gate_runs_before_any_read(self):
        with patch("old_versions.bitcoin.phase11.implementation.final_evaluation.digest", side_effect=AssertionError("read attempted")), \
             patch("old_versions.bitcoin.phase11.implementation.final_evaluation._load_partition", side_effect=AssertionError("partition touched")):
            with self.assertRaises(PermissionError):
                authorized_run(Path("absent"), Path("absent"), False)

    def test_authorized_mock_records_first_access_before_partition_load(self):
        frozen = read(ROOT / SEAL)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"partitions": frozen["partitions"]}))
            frozen["manifest_sha256"] = digest(manifest)
            seal = root / SEAL
            seal.write_text(json.dumps(frozen))
            (root / "protocol.sha256").write_text(digest(seal))
            audit = root / "first_reserved_test_access.json"

            def mock_load(splits, manifest, name):
                self.assertTrue(audit.exists())
                self.assertEqual(name, "test")
                return "synthetic"

            with patch("old_versions.bitcoin.phase11.implementation.final_evaluation.check_model", return_value=(None, None)), \
                 patch("old_versions.bitcoin.phase11.implementation.final_evaluation._load_partition", side_effect=mock_load) as load, \
                 patch("old_versions.bitcoin.phase11.implementation.final_evaluation.evaluate", return_value={"status": "synthetic"}):
                self.assertEqual(authorized_run(root, root, True)["status"], "synthetic")
                original = audit.read_bytes()
                with self.assertRaises(FileExistsError):
                    authorized_run(root, root, True)
                self.assertEqual(audit.read_bytes(), original)
                self.assertEqual(load.call_count, 1)

    def test_frozen_protocol_and_model_identity(self):
        protocol = read(ROOT / SEAL)
        validate(protocol)
        self.assertEqual(digest(ROOT / SEAL), (ROOT / "protocol.sha256").read_text().strip())
        tampered = deepcopy(protocol)
        tampered["environment"]["fee"] = 0
        with self.assertRaisesRegex(ValueError, "rules"):
            validate(tampered)
        for entry in protocol["models"]:
            model, processor = check_model(ROOT, entry, protocol)
            self.assertEqual(model.num_timesteps, 8448)
            self.assertLessEqual(processor._fitted_parameters()["last_fit_available_at"],
                                 protocol["training_end_exclusive_utc"])
        wrong = {**protocol["models"][0], "checkpoint_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "digest"):
            check_model(ROOT, wrong, protocol)

    def test_training_union_only_uses_permitted_files(self):
        from old_versions.bitcoin.shared.dataset_split import SPLIT_DIR
        native_read = Path.read_bytes

        def guard(path):
            if path.name == "test.csv":
                raise AssertionError("Reserved rows requested")
            return native_read(path)

        with patch.object(Path, "read_bytes", guard):
            frame = combined_training(SPLIT_DIR)
        self.assertEqual(len(frame), 29_786)
        self.assertEqual(frame.timestamp.iloc[-1].isoformat(), "2026-02-23T22:00:00+00:00")
        actual = FeatureProcessor().fit(frame)._fitted_parameters()
        self.assertEqual(actual, read(ROOT / "training-normalizer.json"))

    def test_synthetic_final_replay_is_deterministic(self):
        class Cash:
            def predict(self, obs, deterministic=True):
                return 0, None

        frame = candles(1000)
        processor = FeatureProcessor().fit(frame.iloc[:300])
        candidates = [({"role": "V4", "seed": seed}, Cash(), processor) for seed in (42, 123, 456)]
        with TemporaryDirectory() as folder:
            output = Path(folder)
            a = evaluate(frame, candidates, output, rules())
            b = evaluate(frame, candidates, output, rules())
            self.assertEqual(a, b)
            self.assertEqual(a["score"], 0)
            self.assertEqual(a["complete_episodes"], 1)
            self.assertEqual(a["status"], "insufficient coverage")
            records = replay_records(output / "hourly_replays.jsonl.gz")
            self.assertTrue(any(row["scenario"] == "buy_hold" and len(row["fills"]) == 1 for row in records))

    def test_research_metric_reconciliation(self):
        data = read(ROOT / "consolidated_research.json")
        v1 = next(row for row in data["seed_averages"]
                  if row["version"] == "V1" and row["checkpoint"] == "matched 100k")
        self.assertEqual(v1["seeds"], [42, 123, 456])
        original = read(Path(data["source_paths"]["V1"]))
        self.assertAlmostEqual(v1["return"], original["seed_statistics"]["100000"]["720"]["return"]["mean"])
        self.assertAlmostEqual(data["progression"]["V1"]["original_return"], v1["return"])

    def test_replay_discovery_and_independent_elapsed_alignment(self):
        paths = discover()
        self.assertEqual(len(paths), 60)
        path = paths["original", "R2", 42]
        records = [item for item in replay_records(path) if item["scenario"] == "final-standard"]
        self.assertEqual(len(records), 4)
        data = elapsed_mean(records)
        self.assertEqual(len(data), 721)
        self.assertTrue(data["count"].eq(4).all())
        self.assertEqual(data["mean"].iloc[0], 10_000)
        self.assertEqual(len({item["frame"].timestamp.iloc[0] for item in records}), 4)

    def test_replay_rejects_misalignment(self):
        path = discover()["original", "R2", 42]
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            record = json.loads(stream.readline())
        record["hours"][0]["timestamp"] = record["hours"][1]["timestamp"]
        with TemporaryDirectory() as folder:
            f = Path(folder) / "bad.jsonl.gz"
            with gzip.open(f, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "consecutive"):
                replay_records(f)

    @unittest.skipUnless(importlib.util.find_spec("streamlit") and importlib.util.find_spec("plotly"),
                         "Install dashboard requirements")
    def test_dashboard_renders_saved_metrics_and_scrubs(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path("dashboard/legacy_research.py").resolve()), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "+2.74%")
        self.assertEqual(app.metric[1].value, "+3.88%")
        app.slider[0].set_value(24).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.slider[0].value, 24)
        app.toggle[0].set_value(True).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.slider[0].value, 36)


if __name__ == "__main__":
    unittest.main()

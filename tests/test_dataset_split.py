import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from old_versions.bitcoin.shared.dataset_split import build_splits, load_training_data
from old_versions.bitcoin.shared.historical_data import CACHE_FIELDS


class DatasetSplitTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "snapshot.csv"
        self.output = self.root / "split"
        self.timestamps = pd.date_range("2024-01-01", periods=22, freq="h", tz="UTC").delete(5)
        self.write_source(self.timestamps)

    def write_source(self, timestamps):
        with self.source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(CACHE_FIELDS)
            for timestamp in timestamps:
                writer.writerow([timestamp, 100, 110, 90, 100, 0.5, 2, "archive"])

    def test_partitions_cover_source_once_in_chronological_order(self):
        manifest = build_splits(self.source, self.output)
        train, validation = load_training_data(self.output)
        test = pd.read_csv(self.output / "test.csv", parse_dates=["timestamp"])
        self.assertEqual([len(train), len(validation), len(test)], [14, 3, 4])
        self.assertLess(train.timestamp.max(), validation.timestamp.min())
        self.assertLess(validation.timestamp.max(), test.timestamp.min())
        combined = pd.concat([train, validation, test], ignore_index=True)
        self.assertEqual(combined.timestamp.tolist(), self.timestamps.tolist())
        spec = manifest["partitions"]
        self.assertEqual(spec["train"]["end_utc_exclusive"], spec["validation"]["start_utc_inclusive"])
        self.assertEqual(spec["validation"]["end_utc_exclusive"], spec["test"]["start_utc_inclusive"])
        self.assertEqual(spec["train"]["missing_hours"], 1)
        self.assertEqual(manifest["source"]["sha256"], sha256(self.source.read_bytes()).hexdigest())

    def test_rebuild_is_byte_for_byte_reproducible(self):
        first = build_splits(self.source, self.output)
        self.assertEqual(first, build_splits(self.source, self.output))
        second = self.root / "another-split"
        self.assertEqual(first, build_splits(self.source, second))
        for path in self.output.iterdir():
            self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())

    def test_training_loader_works_with_test_and_source_removed(self):
        build_splits(self.source, self.output)
        (self.output / "test.csv").unlink()
        self.source.unlink()
        train, validation = load_training_data(self.output)
        self.assertEqual((len(train), len(validation)), (14, 3))

    def test_changing_future_prices_does_not_affect_train_or_validation(self):
        build_splits(self.source, self.output)
        with self.source.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.reader(stream))
        for row in rows[18:]:
            row[1:5] = ["200", "210", "190", "200"]
        with self.source.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(rows)
        second = self.root / "changed-future"
        build_splits(self.source, second)
        for name in ("train.csv", "validation.csv"):
            self.assertEqual((self.output / name).read_bytes(), (second / name).read_bytes())
        self.assertNotEqual((self.output / "test.csv").read_bytes(), (second / "test.csv").read_bytes())

    def test_rejects_duplicate_and_unordered_timestamps(self):
        for stamps in (self.timestamps[::-1], self.timestamps.insert(1, self.timestamps[0])):
            with self.subTest(stamps=stamps), self.assertRaisesRegex(ValueError, "chronological"):
                self.write_source(stamps)
                build_splits(self.source, self.output)
            self.assertFalse(self.output.exists())

    def test_loader_rejects_tampered_split(self):
        build_splits(self.source, self.output)
        (self.output / "validation.csv").write_bytes((self.output / "test.csv").read_bytes())
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_training_data(self.output)


if __name__ == "__main__":
    unittest.main()

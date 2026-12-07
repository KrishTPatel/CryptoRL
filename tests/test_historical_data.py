from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from old_versions.bitcoin.shared.historical_data import FIELDS, fetch_recent, refresh


def candle(hour, close=100):
    stamp = int(pd.Timestamp(f"2024-01-01T{hour:02}:00Z").timestamp())
    return [stamp, 100, 110, 90, close, 0.5, 2]


def rest_row(hour, close=100):
    row = candle(hour, close)
    return [*row[:5], "101", *row[5:]]


class HistoricalDataTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cache = self.root / "cache"

    def archive(self, rows):
        path = self.root / "quarter.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("market/ETHUSD_60.csv", "ignored")
            archive.writestr("market/XBTUSD_60.csv", "\n".join(
                ",".join(map(str, row)) for row in rows
            ))
        return path

    def refresh(self, **kwargs):
        return refresh(
            self.cache, start="2024-01-01T00:00Z", now="2024-01-01T05:43Z", **kwargs
        )

    def test_archive_normalizes_sorts_filters_and_reports_gaps(self):
        path = self.archive([candle(3), candle(1), candle(1), candle(5)])
        rows, report = self.refresh(archives=[path])
        self.assertEqual(rows.timestamp.dt.hour.tolist(), [1, 3])
        self.assertEqual(str(rows.timestamp.dt.tz), "UTC")
        self.assertEqual(report["missing_hours"], 3)
        self.assertEqual([gap["start"][11:13] for gap in report["gap_ranges"]], ["00", "02", "04"])
        self.assertEqual(report["duplicate_timestamp_rows_removed"], 1)
        self.assertEqual(report["incomplete_rows_removed"], 1)
        self.assertEqual(json.loads((self.cache / "summary.json").read_text()), report)
        offline, _ = self.refresh()
        pd.testing.assert_frame_equal(rows, offline)

    def test_incremental_updates_repair_gaps_and_preserve_archive_precedence(self):
        self.refresh(archives=[self.archive([candle(0), candle(2)])])
        payload = {"error": [], "result": {"XXBTZUSD": [
            rest_row(1), rest_row(2, 105), rest_row(4), rest_row(5)
        ], "last": 0}}
        for _ in range(2):
            with patch("old_versions.bitcoin.shared.historical_data.urlopen", return_value=io.StringIO(json.dumps(payload))):
                rows, report = self.refresh(update=True)
            self.assertEqual(rows.timestamp.dt.hour.tolist(), [0, 1, 2, 4])
            self.assertEqual(rows.close.tolist(), [100, 100, 100, 100])
            self.assertEqual(report["candles_by_source"], {"archive": 2, "rest": 2})
            self.assertEqual(report["rest_uncommitted_rows_excluded"], 1)
        rows, _ = self.refresh(archives=[self.archive([candle(1, 103)])])
        self.assertEqual(rows.close.tolist(), [100, 103, 100, 100])
        self.assertEqual(rows.source.tolist(), ["archive", "archive", "archive", "rest"])

    def test_invalid_and_conflicting_inputs_cannot_replace_cache(self):
        self.refresh(archives=[self.archive([candle(0)])])
        cache_path = self.cache / "candles.csv"
        original = cache_path.read_bytes()
        bad_range = candle(1, 111)
        bad_volume = candle(1)
        bad_volume[5] = -1
        bad_count = candle(1)
        bad_count[6] = 1.5
        off_hour = candle(1)
        off_hour[0] += 60
        for rows in ([bad_range], [bad_volume], [bad_count], [off_hour],
                     [candle(1)[:-1]], [candle(1), candle(1, 101)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.refresh(archives=[self.archive(rows)])
            self.assertEqual(cache_path.read_bytes(), original)

    def test_fixed_end_only_filters_report_window(self):
        path = self.root / "BTCUSD_60.csv"
        path.write_text(",".join(map(str, candle(4))))
        rows, report = self.refresh(archives=[path], end="2023-12-31T20:00-05:00")
        self.assertTrue(rows.empty)
        self.assertEqual(report["missing_hours"], 1)
        rows, _ = self.refresh()
        self.assertEqual(rows.timestamp.dt.hour.tolist(), [4])

    def test_rest_removes_last_row_regardless_of_local_clock(self):
        payload = {"error": [], "result": {"XXBTZUSD": [rest_row(0), rest_row(1)], "last": 0}}
        with patch("old_versions.bitcoin.shared.historical_data.urlopen", return_value=io.StringIO(json.dumps(payload))):
            rows = fetch_recent()
        self.assertEqual(rows[FIELDS].values.tolist(), [candle(0)])

    def test_rest_error_preserves_cache(self):
        self.refresh(archives=[self.archive([candle(0)])])
        payload = {"error": ["EGeneral:Unavailable"]}
        with patch("old_versions.bitcoin.shared.historical_data.urlopen", return_value=io.StringIO(json.dumps(payload))):
            with self.assertRaisesRegex(ValueError, "Unavailable"):
                self.refresh(update=True)
        self.assertEqual(self.refresh()[0].timestamp.dt.hour.tolist(), [0])

    def test_concurrent_imports_preserve_both_batches(self):
        paths = [self.archive([candle(0)]), self.root / "second.zip"]
        paths[0].rename(paths[1])
        self.archive([candle(1)])
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(self.refresh, archives=[path]) for path in paths]
            for job in jobs:
                job.result()
        self.assertEqual(self.refresh()[0].timestamp.dt.hour.tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()

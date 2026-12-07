import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from old_versions.bitcoin.shared.dataset_split import build_splits
from old_versions.bitcoin.shared.feature_processor import FEATURES, FeatureProcessor, fit_from_split
from old_versions.bitcoin.shared.historical_data import CACHE_FIELDS, HOUR


def candles(n=500):
    hours = np.arange(n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        "close": 200 + hours * 0.15 + 4 * np.sin(hours / 10),
        "volume": 15 + 3 * np.cos(hours / 8),
    })


class FeatureProcessorTests(unittest.TestCase):
    def test_future_price_and_volume_cannot_change_earlier_observations(self):
        rows = candles(850)
        processor = FeatureProcessor().fit(rows.iloc[:350])
        changed = rows.copy()
        changed.loc[650:, "close"] *= 5
        changed.loc[650:, "volume"] *= 30
        cutoff = rows.timestamp.iloc[649] + HOUR

        original = processor.indicators(rows)
        mutated = processor.indicators(changed)
        pd.testing.assert_frame_equal(original.loc[:cutoff], mutated.loc[:cutoff], check_exact=True)

        times, windows = processor.observations(rows)
        changed_times, changed_windows = processor.observations(changed)
        prefix_times, prefix_windows = processor.observations(rows.iloc[:650])
        pd.testing.assert_index_equal(times[times <= cutoff], prefix_times)
        pd.testing.assert_index_equal(changed_times[changed_times <= cutoff], prefix_times)
        np.testing.assert_array_equal(windows[times <= cutoff], prefix_windows)
        np.testing.assert_array_equal(changed_windows[changed_times <= cutoff], prefix_windows)
        self.assertFalse(np.array_equal(windows[-1], changed_windows[-1]))

    def test_relative_features_are_invariant_to_price_and_volume_units(self):
        rows = candles()
        processor = FeatureProcessor()
        scaled = rows.assign(close=rows.close * 10, volume=rows.volume * 2)
        pd.testing.assert_frame_equal(
            processor.indicators(rows), processor.indicators(scaled), atol=1e-11, rtol=1e-10
        )

    def test_flat_market_and_measured_relative_volume(self):
        rows = candles().assign(close=100.0, volume=12.0)
        rows.loc[len(rows) - 1, "volume"] = 36.0
        processor = FeatureProcessor().fit(rows.iloc[:-1])
        last = processor.indicators(rows).iloc[-1]
        self.assertEqual(last["rsi_14"], 0.5)
        self.assertEqual(last["relative_volume_24h"], 3.0)
        np.testing.assert_allclose(last.drop(["rsi_14", "relative_volume_24h"]), 0, atol=1e-12)
        self.assertTrue(np.isfinite(processor.transform(rows).to_numpy()).all())

    def test_indicator_reference_on_increasing_prices(self):
        rows = candles().assign(close=lambda data: np.arange(100.0, 100.0 + len(data)))
        last = FeatureProcessor().indicators(rows).iloc[-1]
        close = rows.close.iloc[-1]
        trailing = rows.close.iloc[-20:]
        self.assertAlmostEqual(last["return_1h"], close / (close - 1) - 1)
        self.assertAlmostEqual(last["sma_20_relative"], trailing.mean() / close - 1)
        self.assertAlmostEqual(last["bollinger_upper_relative"],
                               (trailing.mean() + 2 * trailing.std(ddof=0)) / close - 1)
        self.assertEqual(last["rsi_14"], 1)
        self.assertAlmostEqual(last["macd_histogram_relative"],
                               last["macd_relative"] - last["macd_signal_relative"])

    def test_warmup_recovers_after_missing_or_invalid_candle(self):
        rows = candles(850)
        processor = FeatureProcessor(lookback=12).fit(rows.iloc[:300])
        invalid = rows.copy()
        invalid.loc[350, "volume"] = np.nan
        times, windows = processor.observations(invalid)
        missing_times, missing_windows = processor.observations(rows.drop(index=350))
        pd.testing.assert_index_equal(times, missing_times)
        np.testing.assert_array_equal(windows, missing_windows)
        self.assertEqual(windows.shape[1:], (12, len(FEATURES)))
        self.assertEqual(times[0], rows.timestamp.iloc[processor.required_candles - 1] + HOUR)
        first_recovered = rows.timestamp.iloc[350 + processor.required_candles] + HOUR
        self.assertEqual(times[times > rows.timestamp.iloc[350]][0], first_recovered)
        self.assertTrue(np.isfinite(windows).all())

    def test_live_uses_frozen_parameters_and_only_completed_candles(self):
        rows = candles(850)
        processor = FeatureProcessor(lookback=8).fit(rows.iloc[:350])
        as_of = rows.timestamp.iloc[700] + pd.Timedelta(minutes=15)
        live = rows.iloc[501:701].copy()
        live["timestamp"] = live.timestamp.map(lambda stamp: int(stamp.timestamp()))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "parameters.json"
            processor.save(path)
            restored = FeatureProcessor.load(path)
            when, window = restored.latest(live, as_of=as_of)
            times, windows = processor.observations(rows, as_of=as_of)
            self.assertEqual(when, as_of.floor("h"))
            self.assertEqual(when, times[-1])
            np.testing.assert_allclose(window, windows[-1], rtol=1e-6, atol=1e-7)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                restored.latest(live.iloc[:-2], as_of=as_of)
            params = json.loads(path.read_text())
            params["scale"][0] = 0
            path.write_text(json.dumps(params))
            with self.assertRaisesRegex(ValueError, "normalization parameters"):
                FeatureProcessor.load(path)

    def test_fit_from_split_opens_only_training_partition(self):
        rows = candles(500).assign(
            open=lambda frame: frame.close, high=lambda frame: frame.close,
            low=lambda frame: frame.close, trades=1, source="archive"
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, splits = root / "snapshot.csv", root / "splits"
            rows[CACHE_FIELDS].to_csv(source, index=False)
            build_splits(source, splits)
            (splits / "validation.csv").unlink()
            (splits / "test.csv").unlink()
            processor = fit_from_split(splits)
            expected = processor.indicators(rows.iloc[:350])
            scaled = processor.transform(rows.iloc[:350])
            np.testing.assert_allclose(scaled.mean(), 0, atol=1e-6)
            path = root / "params.json"
            processor.save(path)
            params = json.loads(path.read_text())
            self.assertEqual(params["fit_rows"], len(expected))
            self.assertEqual(params["last_fit_available_at"], expected.index[-1].isoformat())

    def test_unfitted_short_or_disordered_input(self):
        processor = FeatureProcessor()
        with self.assertRaisesRegex(ValueError, "Fit on training"):
            processor.observations(candles())
        with self.assertRaisesRegex(ValueError, "contiguous"):
            processor.fit(candles(processor.required_candles - 1))
        with self.assertRaisesRegex(ValueError, "chronological"):
            processor.indicators(candles().iloc[::-1])


if __name__ == "__main__":
    unittest.main()

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from cryptorl.v7.data import BAR, COLUMNS, coinbase, cutoff, normalize
from cryptorl.v7.evaluate import benchmark, replay
from cryptorl.v7.environment import TradingV7, fit
from cryptorl.v7.screen import isolated, prepare, qualifies


class Phase12BTests(unittest.TestCase):
    def test_download_resumes_without_network_and_checks_digest(self):
        stop = cutoff()
        start = stop - 2 * BAR
        rows = [(int(stamp.timestamp()), 100, 101, 99, 100, 1)
                for stamp in (start, start+BAR)]
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            with patch("cryptorl.v7.data._coinbase_page", return_value=rows) as fetch, patch("cryptorl.v7.data.sleep"):
                cached = coinbase(start, stop, cache)
                self.assertEqual(len(cached), 2)
                self.assertEqual(fetch.call_count, 1)
                self.assertTrue(coinbase(start, stop, cache).equals(cached))
                with self.assertRaises(ValueError):
                    coinbase(start, stop+BAR, cache)
                self.assertEqual(fetch.call_count, 1)
            path, = cache.glob("*.json")
            path.write_text(path.read_text().replace("101", "102"))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                coinbase(start, stop, cache)

    def test_single_terminal_page_stays_before_reserved_open(self):
        end = cutoff()
        start = end - BAR
        response = [[int(start.timestamp()), 99, 101, 100, 100, 1]]
        with patch("cryptorl.v7.data.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as urlopen:
            rows = coinbase(start, end)
        query = parse_qs(urlparse(urlopen.call_args.args[0].full_url).query)
        self.assertLess(pd.Timestamp(query["start"][0]), start)
        self.assertEqual(pd.Timestamp(query["end"][0]), start)
        self.assertEqual(len(rows), 1)

    def test_zero_volume_is_a_reported_gap(self):
        stamps = pd.date_range("2024-01-01", periods=3, freq="5min", tz="UTC")
        frame = pd.DataFrame([(stamp, 100, 100, 100, 100, volume)
                              for stamp, volume in zip(stamps, (1, 0, 1))], columns=COLUMNS)
        with self.assertRaises(ValueError):
            normalize(frame, stamps[0], stamps[-1]+BAR)
        bars, quality = normalize(frame, stamps[0], stamps[-1]+BAR, exclude_zero_volume=True)
        self.assertEqual(len(bars), 2)
        self.assertEqual(quality["source_missing"], 0)
        self.assertEqual(quality["zero_volume_excluded"], 1)
        self.assertEqual(quality["segments"], 2)

    def test_screen_folds_leave_confirmation_out(self):
        start, end = pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC")
        times = pd.date_range(start, end, freq="5min", inclusive="left")
        frame = pd.DataFrame({"timestamp": times})
        with patch("cryptorl.v7.screen.fit", return_value={"train_only": True}) as normalizer:
            rows = list(prepare(frame, {"start": start.isoformat(), "end_exclusive": end.isoformat()}))
        self.assertEqual(len(rows), 3)
        for (train, validation, _, _), call in zip(rows, normalizer.call_args_list):
            self.assertEqual(train.timestamp.max()+BAR, validation.timestamp.min())
            self.assertTrue(call.args[0].equals(train))
        self.assertEqual(rows[-1][1].timestamp.max()+BAR, end-pd.Timedelta(days=60))

    def test_frequency_and_exposure_matched_controls(self):
        stamps = pd.date_range("2024-01-01", periods=600, freq="5min", tz="UTC")
        prices = 100 + np.sin(np.arange(len(stamps))/20)
        frame = pd.DataFrame(dict(zip(COLUMNS, (stamps, prices, prices, prices, prices, np.ones(len(stamps))))))
        env = TradingV7(frame, fit(frame), steps=288, costs=2)
        index = int(env.starts[0])
        actor = replay(env, benchmark("random5", 42), index)
        frequency = replay(env, benchmark("frequency_match", 42, actor), index)
        exposure = replay(env, benchmark("exposure_match", 42, actor), index)
        self.assertEqual(actor["metrics"]["trades"], frequency["metrics"]["trades"])
        self.assertAlmostEqual(actor["metrics"]["mean_exposure"], exposure["metrics"]["mean_exposure"], places=10)

    def test_screen_promotion_requires_financial_and_risk_improvement(self):
        self.assertEqual(len(isolated()), 9)
        candidate = dict(mean_return=.02, mean_exposure_relative_return=.01, positive_episodes=5,
                         episodes=9, fold_returns={"1": .01, "2": .01, "3": -.01}, seed_returns={"42": .01}, worst_drawdown=.02, median_turnover=5, flagged_episodes=0)
        control = dict(mean_return=-.05, worst_drawdown=.05, median_turnover=10)
        self.assertTrue(qualifies(candidate, control))
        for change in ({"mean_return": -.01}, {"worst_drawdown": .06}, {"flagged_episodes": 1},
                       {"positive_episodes": 4}, {"mean_exposure_relative_return": 0}):
            self.assertFalse(qualifies(candidate | change, control))

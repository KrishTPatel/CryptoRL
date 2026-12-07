import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from cryptorl.etf.data import frozen_feature_digest, DEFAULT
from cryptorl.paths import ROOT
from dashboard.charts.terminal import etf_fills
from portfoliorl.analysis import cohort
from portfoliorl.market_data import parse_chart, quote_status


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.payload = {"chart":{"result":[{
            "meta":{"symbol":"SPY","currency":"USD","instrumentType":"ETF",
                    "regularMarketPrice":102,"regularMarketTime":1764619200},
            "timestamp":[1764618900,1764619200],
            "indicators":{"quote":[{"open":[100,101],"high":[102,103],"low":[99,100],
                                     "close":[101,102],"volume":[1000,2000]}]}
        }]}}

    def test_market_ingestion_and_duplicate_rejection(self):
        history = parse_chart(self.payload,"SPY")
        self.assertEqual(history["bars"][-1]["close"],102)
        self.assertIsNone(history["bid"])
        item = self.payload["chart"]["result"][0]
        item["timestamp"][1] = item["timestamp"][0]
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            parse_chart(self.payload,"SPY")

    def test_quote_freshness_flags(self):
        quote = parse_chart(self.payload,"SPY")
        now = pd.Timestamp(quote["quote_at"],unit="s",tz="UTC")
        self.assertEqual(quote_status(quote,now,market_open=True),"Delayed")
        self.assertEqual(quote_status(quote,now+pd.Timedelta(minutes=30),market_open=True),"Stale")
        self.assertEqual(quote_status(quote,now,market_open=False,last_close=now),"Cached · market closed")
        self.assertEqual(quote_status(quote,now,market_open=True,fetch_error=True),"Cached · provider unavailable")

    def test_regular_session_dst(self):
        import exchange_calendars as xc
        calendar = xc.get_calendar("XNYS",start="2025-03-03",end="2025-03-14")
        self.assertEqual(calendar.session_open("2025-03-07").hour,14)
        self.assertEqual(calendar.session_open("2025-03-10").hour,13)

    def test_markers_only_from_verified_trade_records(self):
        figure = go.Figure()
        events = [{"decision":"2024-01-02","date":"2024-01-03","target":[1,0],"trades":[]},
                  {"decision":"2024-01-03","date":"2024-01-04",
                   "trades":[{"symbol":"GLD","side":"Buy","quantity":3,"price":100.,
                              "fee":.10,"slippage":.2}]}]
        etf_fills(figure,events,"SPY","paper-test")
        self.assertEqual(len(figure.data),0)
        etf_fills(figure,events,"GLD","paper-test")
        self.assertEqual(list(figure.data[0].x),["2024-01-04"])
        self.assertIn("paper-test",figure.data[0].text[0])

    def test_bitcoin_archive_paths(self):
        archive = ROOT/"old_versions/bitcoin"
        self.assertTrue((archive/"V4/evaluate_ppo_v4.py").is_file())
        self.assertTrue((archive/"shared/feature_processor.py").is_file())
        self.assertTrue((archive/"phase11/implementation/protocol.py").is_file())
        self.assertIn("V7", (ROOT/"cryptorl/v7/data.py").resolve().parts)

    @unittest.skipUnless((DEFAULT/"freeze.json").is_file(),"Local ETF artifacts unavailable")
    def test_frozen_hashes_and_read_only_attribution(self):
        migration = json.loads((ROOT/"docs/repository_migration.json").read_text())
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        # The official ledger can legitimately advance after migration.
        for path, expected in migration["unchanged_sha256"].items():
            if path != "runs/etf/paper.json":
                self.assertEqual((frozen_feature_digest() if path == "feature_processor.py" else digest(ROOT/path)),expected,path)
        primary = DEFAULT/"paper.json"
        before = digest(primary)
        summary, series = cohort(DEFAULT)
        self.assertAlmostEqual(series["B-42-25000"]["contribution"].sum().sum(),
                               summary["models"]["B-42-25000"]["1"]["ending_equity"]-10000.,places=7)
        self.assertEqual(digest(primary),before)

"""Final account, archive, scheduler, and dashboard integration checks."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from cryptorl.etf.data import DEFAULT,digest,write
from portfoliorl.application.history import archive,cohort_curve,index
from portfoliorl.application.models import inventory,load_policy
from portfoliorl.application.paper import account_path,initialize,tick
from portfoliorl.market_data import quote_status
from portfoliorl.v8.training import fold_map


class Holds:
    def predict(self,observation,deterministic):
        if observation.shape!=(50,) or not deterministic:
            raise AssertionError("Observation or inference mode differs")
        return np.zeros(6),None


class FinalApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel=inventory()
        cls.item=cls.panel["TQC-42"]
        cls.frame=fold_map()["2015-16"].history
        cls.days=cls.frame.index[350:353]
        cls.clocks=[day.tz_localize("America/New_York")+pd.Timedelta(hours=18) for day in cls.days]

    def feed(self,symbols,calendar,now,eligible):
        return self.frame.loc[:eligible].tail(270).copy()

    def test_locked_models_run_deterministically(self):
        for item in self.panel.values():
            model=load_policy(item["path"],item["sha256"])
            self.assertEqual(model.seed,item["seed"])
            self.assertEqual(model.num_timesteps,100352)
            self.assertEqual(model.buffer_size,100000)
            obs=np.zeros(50,dtype=np.float32)
            a,_=model.predict(obs,deterministic=True)
            b,_=model.predict(obs,deterministic=True)
            np.testing.assert_array_equal(a,b)
            self.assertTrue(np.all(np.abs(a)<=1))

    def test_cash_initialization_restart_and_exact_hold(self):
        official=[DEFAULT/"paper.json",*sorted((DEFAULT/"paper_accounts").glob("B-*.json"))]
        original={p:digest(p) for p in official}
        with TemporaryDirectory() as temp:
            root=Path(temp)
            for name,item in self.panel.items():
                state=initialize(root,name,item,self.clocks[0])
                self.assertEqual(state["holdings"]["cash"],10000.)
                self.assertFalse(state["events"])
                self.assertIsNone(state["last_session"])
            first=tick(root,"TQC-42",self.item,self.clocks[0],self.feed,Holds())
            self.assertFalse(first["events"])
            self.assertEqual(first["pending"]["intensity"],0)
            second=tick(root,"TQC-42",self.item,self.clocks[1],self.feed,Holds())
            self.assertEqual(second["events"][0]["status"],"Hold")
            self.assertFalse(second["events"][0]["trades"])
            self.assertEqual(second["holdings"]["cash"],10000.)
            before=digest(account_path(root,"TQC-42"))
            self.assertEqual(tick(root,"TQC-42",self.item,self.clocks[1],self.feed,Holds()),second)
            self.assertEqual(digest(account_path(root,"TQC-42")),before)
            self.assertFalse(initialize(root,"TQC-123",self.panel["TQC-123"],self.clocks[1])["events"])
        self.assertEqual(original,{p:digest(p) for p in official})

    def test_stale_bars_leave_ledger_unchanged(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            now=self.clocks[1]
            initialize(root,"TQC-42",self.item,now)
            path=account_path(root,"TQC-42")
            before=digest(path)
            with self.assertRaisesRegex(ValueError,"stale"):
                tick(root,"TQC-42",self.item,now,lambda *_:self.frame.loc[:self.days[0]],Holds())
            self.assertEqual(before,digest(path))
            with self.assertRaises(OSError):
                def offline(*_):
                    raise OSError("provider offline")
                tick(root,"TQC-42",self.item,now,offline,Holds())
            self.assertEqual(before,digest(path))
        self.assertEqual(quote_status({"quote_at":int(now.timestamp())-1800},now,market_open=True),"Stale")

    def test_archive_cohort_balances_and_dashboard_data(self):
        _,registry=index()
        for key in registry:
            self.assertEqual(len(archive(*key)),229)
        mean=cohort_curve("TQC100",1)[-1]["equity"]
        self.assertAlmostEqual(mean,10932.888,places=2)
        self.assertEqual(archive("TQC100",42,1)[0]["date"],"2026-01-02")

    def test_queued_rebalance_settles_at_modeled_open(self):
        class Rebalance:
            def predict(self, observation, deterministic):
                return np.array([1., -1., -1., -1., -1., 1.]), None

        with TemporaryDirectory() as temp:
            root = Path(temp)
            queued = tick(root, "TQC-42", self.item, self.clocks[0], self.feed, Rebalance())
            self.assertEqual(queued["pending"]["intensity"], 1.)
            settled = tick(root, "TQC-42", self.item, self.clocks[1], self.feed, Holds())
            self.assertEqual(settled["events"][0]["status"], "Filled")
            self.assertEqual([trade["symbol"] for trade in settled["events"][0]["trades"]], ["SPY"])
            self.assertEqual(settled["pending"]["intensity"], 0.)

    def test_overview_charts_and_queued_hold(self):
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as temp:
            runtime = Path(temp)
            tick(runtime, "TQC-42", self.item, self.clocks[0], self.feed, Holds())
            quote = {"price": 101., "quote_at": 1796668200,
                     "bars": [{"timestamp": 1796668200, "open": 100., "high": 102.,
                               "low": 99., "close": 101., "volume": 1000}]}
            write(runtime / "quotes.json", {"symbols": {
                symbol: {"intervals": {"1d": quote, "5m": quote}}
                for symbol in ("SPY", "QQQ", "TLT", "GLD")
            }})
            terminal = Path(__file__).resolve().parents[1] / "dashboard/terminal.py"
            with patch("portfoliorl.application.models.RUNTIME", runtime), patch.dict(os.environ, {"PORTFOLIORL_REPLAY": "0"}):
                page = AppTest.from_file(str(terminal), default_timeout=20).run()
                self.assertTrue(any("Queued Hold" in message.value for message in page.info))
                for asset in ("SPY", "QQQ", "TLT", "GLD", "Portfolio equity"):
                    page.selectbox(key="market-asset").select(asset).run()
                    self.assertFalse(list(page.exception))
                    self.assertEqual(len(page.get("plotly_chart")), 1)
                page.selectbox(key="market-asset").select("QQQ").run()
                page.selectbox(key="interval-QQQ").select("5m").run()
                next(box for box in page.selectbox if box.label == "Chart type").select("Candles").run()
                self.assertFalse(list(page.exception))
                self.assertEqual(len(page.get("plotly_chart")), 1)

    def test_unified_launcher_help(self):
        result=subprocess.run([sys.executable,"scripts/run_app.py","--help"],capture_output=True,text=True,check=True)
        self.assertIn("--offline",result.stdout)

    def test_offline_dashboard_renders_without_market_api(self):
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest
        with patch.dict(os.environ,{"PORTFOLIORL_REPLAY":"1"}), patch(
            "portfoliorl.market_data.yahoo",side_effect=AssertionError("Offline mode called Yahoo")
        ):
            terminal=Path(__file__).resolve().parents[1]/"dashboard/terminal.py"
            page=AppTest.from_file(str(terminal)).run(timeout=20)
            self.assertFalse(list(page.exception))
            self.assertEqual(page.selectbox(key="terminal-workspace").options,["Historical Replay","Research Results"])
            self.assertTrue(any("Simulated equity"==metric.label for metric in page.metric))

from contextlib import closing
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from cryptorl.inference import distribution, frozen_models, observation
from cryptorl.market_data import HOUR, Quote, completed_candles
from cryptorl.paper_trading.engine import tick
from cryptorl.paths import FROZEN, ROOT
from cryptorl.portfolio import execute, mark
from cryptorl.storage import CLOCK, MODEL_KEYS, connect_db, control_session, create_session, initialize, transaction
from old_versions.bitcoin.phase11.implementation.protocol import digest, validate
from old_versions.bitcoin.shared.recurrent_inference import RecurrentInference
from old_versions.bitcoin.V4.trading_env_v4 import CryptoTradingEnvV4


SLOT = CLOCK * 40000


def history(slot, count=197):
    return [(slot - (count-i) * HOUR, 100_000+i, 100_020+i, 99_990+i, 100_010+i, 100+i%11)
            for i in range(count)]


def quote(now, price=100_000):
    return Quote(now, now - .2, price, price-1, price+1, "synthetic")


class TerminalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native = Path.read_bytes

        def guard(path):
            if path.name == "test.csv":
                raise AssertionError("Reserved test dataset requested")
            return native(path)

        with patch.object(Path, "read_bytes", guard):
            cls.protocol, cls.models = frozen_models()

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "paper.sqlite3"
        initialize(self.path)

    def query(self, sql, params=()):
        with closing(connect_db(self.path, readonly=True)) as con:
            return [dict(row) for row in con.execute(sql, params)]

    def step(self, now, *, bars=(), ticker=None):
        tick(self.path, self.models, self.protocol["environment"], ticker, bars, now=now)

    def test_frozen_integrity_and_training_identical_live_observation(self):
        validate(self.protocol)
        self.assertEqual(set(self.models), set(MODEL_KEYS))
        self.assertEqual(digest(FROZEN / "evaluation_protocol.json"), (FROZEN / "protocol.sha256").read_text().strip())
        _, model, processor = self.models["V4-42"]
        data = history(SLOT, 220)
        past = data[:197]
        cutoff = past[-1][0]+HOUR
        state = {"cash": 10_000., "btc": 0., "hourly_peak": 10_000., "last_action": 0, "initial": 10_000.}
        _, live, raw, _, _ = observation(processor, data, cutoff, state)
        candles = pd.DataFrame(data, columns=["timestamp", "open", "high", "low", "close", "volume"])
        env = CryptoTradingEnvV4(candles, processor, mode="validation", episode_steps=12, decision_hours=12)
        historical, _ = env.reset()
        np.testing.assert_array_equal(live, historical)
        self.assertEqual(len(raw), 269)
        action, probs, _ = distribution(model, live)
        self.assertEqual(action, int(model.predict(live, deterministic=True)[0]))
        self.assertAlmostEqual(sum(probs), 1., places=6)

    def test_utc_candle_completion_order_and_conflicts(self):
        data = [[i, o, h, l, c, 0, v, 1] for i,o,h,l,c,v in history(SLOT, 3)]
        self.assertEqual(completed_candles(data, SLOT), history(SLOT, 3)[:-1])
        self.assertEqual(completed_candles([data[1],data[0],data[1]], SLOT, drop_last=False),
                         history(SLOT, 3)[:2])
        with self.assertRaises(ValueError):
            completed_candles([data[0], [*data[0][:6], 1, 1]], SLOT, drop_last=False)

    def test_portfolio_cost_basis_and_equity(self):
        buy = execute(10000, 0, 0, 1, 100_000, .25, .001, .0005)
        self.assertEqual(buy.cash, 7500)
        self.assertAlmostEqual(buy.quantity, 2500/1.001/100050)
        sell = execute(buy.cash, buy.btc, buy.basis, 2, 120_000, .25, .001, .0005)
        end = mark(sell.cash, sell.btc, sell.basis, 10_000, 120_000, 10_000)
        self.assertAlmostEqual(end["pnl"], sell.realized+end["unrealized"])
        self.assertGreaterEqual(sell.btc, 0)
        self.assertGreaterEqual(sell.cash, 0)
        self.assertEqual(mark(sell.cash, sell.btc, sell.basis, 10_000, 20_000, 11_000)["peak"], 11_000)
        self.assertIsNone(execute(10000, 0, 0, 2, 100_000, .25, .001, .0005))

    def test_all_frozen_models_record_probabilities_and_restart_state(self):
        sid = create_session(self.path, MODEL_KEYS, now=SLOT-5)
        self.step(SLOT+1, bars=history(SLOT), ticker=quote(SLOT+.8))
        results = self.query("SELECT model,status,data FROM decisions")
        models = [row for row in results if row["model"] in MODEL_KEYS]
        self.assertEqual(len(models), 6)
        self.assertTrue(all(len(json.loads(row["data"])["probabilities"]) == 3 for row in models))
        self.assertEqual(len(self.query("SELECT * FROM trades")), 0)
        self.step(SLOT+6, ticker=quote(SLOT+5.8, 105_000))
        first = self.query("SELECT * FROM trades")
        self.step(SLOT+7, ticker=quote(SLOT+5.8, 105_000))
        self.assertEqual(self.query("SELECT * FROM trades"), first)
        self.assertTrue(first)  # The buy-and-hold benchmark is guaranteed to fill.
        stored = self.query("SELECT state FROM portfolios WHERE session=? AND name='R2-42'", (sid,))
        persisted = json.loads(stored[0]["state"])["rnn"]
        self.assertEqual(np.array(persisted).shape, (2,1,1,64))
        v = json.loads(next(row["data"] for row in models if row["model"]=="R2-42"))["observation"]
        policy = self.models["R2-42"][1]
        test = RecurrentInference(policy)
        test.state = tuple(np.array(x,dtype=np.float32) for x in persisted)
        expected = int(test.predict(np.asarray(v,dtype=np.float32), [False]))
        actual, _, _ = distribution(policy, np.asarray(v,dtype=np.float32), persisted)
        self.assertEqual(expected, actual)
        before = self.query("SELECT data FROM snapshots WHERE model='Buy & hold' ORDER BY observed DESC LIMIT 1")
        self.step(SLOT+12, ticker=quote(SLOT+11.8, 110_000))
        after = self.query("SELECT data FROM snapshots WHERE model='Buy & hold' ORDER BY observed DESC LIMIT 1")
        self.assertGreater(json.loads(after[0]["data"])["equity"], json.loads(before[0]["data"])["equity"])
        self.assertEqual(len(self.query("SELECT DISTINCT name FROM portfolios")), 12)

    def test_gap_stale_missed_and_paused(self):
        sid = create_session(self.path, ("V4-42",), now=SLOT-5)
        self.step(SLOT+1, bars=history(SLOT)[1:], ticker=quote(SLOT+.9))
        self.assertFalse(self.query("SELECT * FROM decisions"))
        self.step(SLOT+2, bars=history(SLOT), ticker=quote(SLOT-100))
        self.assertFalse(self.query("SELECT * FROM decisions"))
        control_session(self.path, sid, "paused", SLOT+3)
        self.step(SLOT+4, ticker=quote(SLOT+3.9))
        self.step(SLOT+8, ticker=quote(SLOT+7.9))
        self.assertFalse(self.query("SELECT * FROM trades"))
        self.assertTrue(self.query("SELECT * FROM decisions WHERE status='suppressed'"))
        self.step(SLOT+CLOCK+601)
        self.assertTrue(self.query("SELECT * FROM decisions WHERE status='missed'"))
        control_session(self.path, sid, "stopped", SLOT+CLOCK+602)
        self.assertNotEqual(sid, create_session(self.path, ("V4-42",), now=SLOT+CLOCK+603))

    def test_simultaneous_writers_and_rollback(self):
        from concurrent.futures import ThreadPoolExecutor

        create_session(self.path, ("V4-42",), now=SLOT-5)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda _:self.step(SLOT+1, bars=history(SLOT), ticker=quote(SLOT+.9)), range(2)))
        self.assertEqual(len(self.query("SELECT * FROM decisions")), 7)
        with self.assertRaises(RuntimeError):
            with transaction(self.path) as con:
                con.execute("DELETE FROM decisions")
                raise RuntimeError("rollback")
        self.assertEqual(len(self.query("SELECT * FROM decisions")), 7)

    @unittest.skipUnless(importlib.util.find_spec("streamlit"), "Dashboard dependencies unavailable")
    def test_terminal_navigation_reads_without_execution(self):
        from streamlit.testing.v1 import AppTest
        import dashboard.services as service

        create_session(self.path, ("V4-42",), now=SLOT-5)
        self.step(SLOT+1, bars=history(SLOT), ticker=quote(SLOT+.9))
        self.step(SLOT+5, ticker=quote(SLOT+4.9))
        count = len(self.query("SELECT * FROM decisions"))
        native = service.rows
        with patch("dashboard.services.rows", side_effect=lambda q,p=(),path=None:native(q,p,self.path)), \
             patch("cryptorl.paths.PAPER_DB", self.path):
            dashboard = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=25).run()
            self.assertFalse(dashboard.exception)
            for name in ("Model Decisions", "Portfolio Comparison", "Trade History", "Historical Replay",
                         "Research Overview", "Training Monitor", "Model Architecture", "System Status", "Settings"):
                dashboard.sidebar.radio[0].set_value(name).run()
                self.assertFalse(dashboard.exception, name)
            dashboard.sidebar.radio[0].set_value("Historical Replay").run()
            dashboard.selectbox[0].set_value(("extra-2024", "R2", 42)).run()
            dashboard.slider[0].set_value(24).run()
            next(button for button in dashboard.button if button.label.startswith("Verify recurrent")).click().run()
            self.assertFalse(dashboard.exception)
            self.assertIn("Verified 2 recorded decisions", dashboard.success[0].value)
        self.assertEqual(count, len(self.query("SELECT * FROM decisions")))


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from cryptorl.etf.data import COLUMNS, digest, load, parse
from cryptorl.etf.env import INITIAL, PortfolioEnv, fit, market_features, project
from cryptorl.etf.evaluate import replay


def market(length=350):
    index = pd.bdate_range("2017-01-02", periods=length)
    days = np.arange(length)
    blocks = {}
    for j, symbol in enumerate(("SPY", "QQQ")):
        close = (100 + 10*j) * np.exp(.0007*days + .02*np.sin(days/(5+j)))
        opened = close * 1.004
        blocks[symbol] = pd.DataFrame(dict(open=opened, close=close, low=close*.99,
                                          high=opened*1.01, volume=10000 + days), index=index)
    return pd.concat({name: block[list(COLUMNS)] for name, block in blocks.items()}, axis=1)


class ETFTests(unittest.TestCase):
    def setUp(self):
        self.frame = market()
        self.norm = fit(self.frame.iloc[:260])
        self.env = PortfolioEnv(self.frame, self.norm, start=self.frame.index[275], cost=1)
        self.env.reset()

    def test_causal_features_and_training_normalizer(self):
        before = market_features(self.frame.iloc[:260])
        later = self.frame.copy()
        later.iloc[260:] *= 20
        pd.testing.assert_frame_equal(before, market_features(later).iloc[:260])
        self.assertEqual(self.norm, fit(later.iloc[:260]))
        self.assertEqual(self.norm["last_fit"], str(self.frame.index[259].date()))
        self.assertEqual(self.env.observation().shape, self.env.observation_space.shape)

    def test_allocation_vertices_and_weights(self):
        np.testing.assert_allclose(project(np.array([-1.,-1.,1.])), [0,0,1])
        np.testing.assert_allclose(project(np.array([1.,-1.,-1.])), [1,0,0])
        rng = np.random.default_rng(42)
        for signals in rng.uniform(-1,1,(100,3)):
            allocation = project(signals)
            self.assertAlmostEqual(allocation.sum(), 1.)
            self.assertGreaterEqual(allocation.min(), 0.)

    def test_exact_hold_and_overnight_mark(self):
        self.env.step([1,-1,-1,1])
        before_shares = self.env.shares.copy()
        before_cash = self.env.cash
        following = self.env.i+1
        _, _, _, _, info = self.env.step([-1,1,-1,0])
        np.testing.assert_array_equal(before_shares, self.env.shares)
        self.assertEqual(self.env.cash, before_cash)
        self.assertEqual(info["costs"], 0.)
        self.assertEqual(info["trades"], [])
        self.assertAlmostEqual(info["equity"], before_cash+before_shares @ self.env.closes[following])

    def test_financially_feasible_full_and_partial_rebalances(self):
        first = self.env.i+1
        _, _, _, _, info = self.env.step([1,-1,-1,.5])
        bought = 5000/self.env.opens[first,0]
        self.assertAlmostEqual(self.env.shares[0], bought)
        self.assertAlmostEqual(info["slippage"], 5000*self.env.slip)
        self.assertAlmostEqual(info["fees"], 5000*(1+self.env.slip)*self.env.fee)
        self.assertAlmostEqual(self.env.cash, INITIAL-5000-info["costs"])
        _, _, _, _, info = self.env.step([-1,1,-1,1])
        self.assertEqual([trade["side"] for trade in info["trades"]], ["Sell","Buy"])
        self.assertAlmostEqual(self.env.shares[0], 0.)
        self.assertGreaterEqual(self.env.shares[1], 0.)
        self.assertGreaterEqual(self.env.cash, 0.)
        self.assertAlmostEqual(info["equity"], self.env.cash+self.env.shares @ self.env.closes[self.env.i])

    def test_standard_cost_and_cash_baselines(self):
        cash = replay(self.env, name="Cash")
        self.assertEqual(cash["metrics"]["ending_equity"], INITIAL)
        self.assertEqual(cash["metrics"]["trades"], 0)
        buy = replay(self.env, name="SPY buy and hold")
        end = self.env.closes[-1,0]
        opened = self.env.opens[self.env.start+1,0]
        self.assertAlmostEqual(buy["metrics"]["ending_equity"],
                               INITIAL * end / (opened*(1+self.env.slip)*(1+self.env.fee)))
        self.assertEqual(buy, replay(self.env, name="SPY buy and hold"))

    def test_adjusted_ohlc_corporate_actions(self):
        body = {"chart": {"result": [{
            "meta": {"symbol": "SPY", "currency": "USD", "instrumentType": "ETF"},
            "timestamp": [1704205800, 1704292200],
            "events": {"dividends": {"x": {"amount": 1}}, "splits": {"y": {"numerator": 2}}},
            "indicators": {"quote": [{"open": [100.,99.], "high": [100.,99.], "low": [100.,99.],
                                       "close": [100.,99.], "volume": [1000,1001]}],
                           "adjclose": [{"adjclose": [99.,99.]}]}
        }]}}
        adjusted, events = parse(body, "SPY")
        np.testing.assert_allclose(adjusted.open, [99,99])
        self.assertEqual(events, {"dividends":1,"splits":1})
        self.assertEqual(adjusted.volume.tolist(), [1000,1001])

    def test_reserved_split_and_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError,"reserved"):
                load(root,"test")
            data = self.frame.iloc[:10].copy()
            data.index = pd.bdate_range("2022-01-03",periods=10)
            path = root/"train.csv"
            data.to_csv(path)
            (root/"dataset.json").write_text(json.dumps({"universe":["SPY","QQQ"],
                                                        "partitions":{"train":{"rows":10,"sha256":digest(path)}}}))
            with self.assertRaisesRegex(ValueError,"split"):
                load(root,"train")

    def test_checkpoint_loading_and_deterministic_policy_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"model.zip"
            model = PPO("MlpPolicy", self.env, n_steps=16, batch_size=8, seed=42, device="cpu")
            model.save(path)
            loaded = PPO.load(path, device="cpu")
            self.assertEqual(replay(self.env,model=model), replay(self.env,model=loaded))


class ETFPaperTests(unittest.TestCase):
    def test_exchange_early_close_and_weekend(self):
        import exchange_calendars as xc
        from cryptorl.etf.paper import due_session
        calendar = xc.get_calendar("XNYS", start="2025-11-01", end="2025-12-10")
        friday = pd.Timestamp("2025-11-28")
        self.assertEqual(calendar.session_close(friday).hour, 18)
        self.assertEqual(due_session(calendar, pd.Timestamp("2025-11-28 18:20Z")), pd.Timestamp("2025-11-26"))
        self.assertEqual(due_session(calendar, pd.Timestamp("2025-11-29 12:00Z")), friday)

    def test_forward_paper_reuses_only_the_previously_scheduled_order(self):
        import exchange_calendars as xc
        from cryptorl.etf.paper import advance

        class Policy:
            def predict(self, observation, deterministic):
                return np.array([1.,-1.,-1.,1.]), None

        calendar = xc.get_calendar("XNYS", start="2023-01-01", end="2025-12-31")
        frame = market()
        frame.index = calendar.sessions[:len(frame)]
        protocol = {"model":"test_model", "normalizer":fit(frame.iloc[:260])}
        first, final = frame.index[-3],frame.index[-1]
        prior = frame.loc[:first]
        state = advance(prior, calendar, calendar.session_close(first)+pd.Timedelta(hours=1),
                        protocol,Policy(),None)
        self.assertEqual(state["holdings"]["equity"], INITIAL)
        self.assertEqual(state["events"], [])
        self.assertEqual(state["pending"]["date"], str(frame.index[-2].date()))
        state = advance(frame, calendar,calendar.session_close(final)+pd.Timedelta(hours=1),
                        protocol,Policy(),state)
        filled, missed = state["events"]
        self.assertTrue(filled["scheduled"])
        self.assertEqual(filled["trades"][0]["side"], "Buy")
        self.assertFalse(missed["scheduled"])
        self.assertEqual(missed["trades"], [])
        self.assertEqual(state["last_session"],str(final.date()))
        snapshot = json.dumps(state,sort_keys=True)
        resumed = json.loads(snapshot)
        replayed = advance(frame,calendar,calendar.session_close(final)+pd.Timedelta(hours=2),
                           protocol,Policy(),resumed)
        self.assertEqual(json.dumps(replayed,sort_keys=True),snapshot)
        orders = [trade["order_id"] for event in state["events"] for trade in event["trades"]]
        self.assertEqual(len(set(orders)),len(orders))

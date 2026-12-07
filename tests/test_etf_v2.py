import json
import unittest

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from cryptorl.etf.data import frozen_feature_digest, DEFAULT, digest
from cryptorl.etf.env import PortfolioEnv, market_features
from cryptorl.paths import ROOT
from portfoliorl.v2.features import GROUPS, WARMUP, fit_market, market, portfolio_values
from portfoliorl.v2.protocol import folds
from portfoliorl.v2.run import build, make_env
from test_etf import market as fixture


def prices():
    base = fixture(420)
    return pd.concat([base,base.rename(columns={"SPY":"TLT","QQQ":"GLD"},level=0).mul(1.2)],axis=1)


class V2FeatureTests(unittest.TestCase):
    def test_causal_feature_generation(self):
        frame = prices()
        broken = frame.copy()
        broken.iloc[350:] *= 6
        pd.testing.assert_frame_equal(market(frame,GROUPS["All"]).iloc[:350],
                                      market(broken,GROUPS["All"]).iloc[:350])
        pd.testing.assert_frame_equal(market(frame,()),market_features(frame))

    def test_multi_horizon_returns(self):
        frame = prices()
        feature = market(frame,("M",))
        close = frame["SPY"].close
        for horizon in (120,252):
            self.assertAlmostEqual(feature["M",f"SPY.return{horizon}"].iloc[-1],
                                   close.iloc[-1]/close.iloc[-1-horizon]-1)
        acceleration = np.log(close.iloc[-1])-2*np.log(close.iloc[-21])+np.log(close.iloc[-41])
        self.assertAlmostEqual(feature["M","SPY.acceleration20"].iloc[-1],acceleration)

    def test_relative_strength_uses_same_timestamp(self):
        frame = prices()
        features = market(frame,("R",))
        close = frame.xs("close",axis=1,level=1)
        ret = close.pct_change(60)
        rank = (ret.iloc[-1].rank()-1)/3-.5
        self.assertAlmostEqual(features["R","SPY.rank60"].iloc[-1],rank.SPY)
        risk_adjusted = ret.iloc[-1]/close.pct_change().tail(60).std(ddof=0)/np.sqrt(60)
        self.assertAlmostEqual(features["R","QQQ.relative_risk_adjusted60"].iloc[-1],
                               risk_adjusted.QQQ-risk_adjusted.mean())

    def test_rolling_regime_features(self):
        frame = prices()
        returns = frame.xs("close",axis=1,level=1).pct_change()
        features = market(frame,("G",))
        pair20 = returns.SPY.tail(20).corr(returns.TLT.tail(20))
        pair60 = returns.SPY.tail(60).corr(returns.TLT.tail(60))
        self.assertAlmostEqual(features["G","SPY_TLT_correlation_shift"].iloc[-1],pair20-pair60)
        last = frame["SPY"].close.tail(60)
        self.assertAlmostEqual(features["G","SPY.drawdown60"].iloc[-1],last.iloc[-1]/last.max()-1)
        self.assertAlmostEqual(features["G","SPY.vol10_to_60"].iloc[-1],
                               returns.SPY.tail(10).std(ddof=0)/returns.SPY.tail(60).std(ddof=0))

    def test_portfolio_values_before_and_after_zero_trade(self):
        result = portfolio_values(np.array([.5,0,0,0,.5]),10000.,np.array([5000.,0,0,0]),
                                  np.array([4500.,0,0,0]),np.array([10000.]*5+[10100.]),
                                  np.array([1,0,0,0]))
        self.assertEqual(len(result),8)
        self.assertAlmostEqual(result[0],.5)
        self.assertAlmostEqual(result[1],np.log(1.01))
        self.assertAlmostEqual(result[3],.05)
        self.assertAlmostEqual(result[-1],.5)

    def test_normalization_rejects_post_warmup_gaps(self):
        frame = market(prices(),("M",))
        fit = fit_market(frame.iloc[:330])
        self.assertEqual(fit["sessions"],330-WARMUP)
        self.assertEqual(fit["fit_through"],str(frame.index[329].date()))
        frame.iloc[300,0] = np.nan
        with self.assertRaisesRegex(ValueError,"Missing"):
            fit_market(frame.iloc[:330])

    @unittest.skipUnless((DEFAULT/"freeze.json").is_file(),"Local ETF artifacts unavailable")
    def test_matched_development_timestamps_and_normalizers(self):
        fold = next(folds())
        sizes = []
        expected = [50,66,59,65,58,98]
        for cfg in GROUPS:
            features,norm,center = build(fold,cfg)
            self.assertLess(pd.Timestamp(norm["fit_through"]),fold.evaluation[0])
            env = make_env(fold,cfg,(features,norm,center))
            obs,_ = env.reset(seed=42)
            self.assertLess(env.dates[env.i],fold.evaluation[0])
            value,_,_,_,row = env.step(np.zeros(env.action_space.shape))
            self.assertEqual(row["date"],str(fold.evaluation[0].date()))
            self.assertEqual(row["intensity"],0)
            self.assertFalse(row["trades"])
            self.assertEqual(obs.shape,value.shape)
            sizes.append(len(obs))
        self.assertEqual(sizes,expected)

    @unittest.skipUnless((DEFAULT/"freeze.json").is_file(),"Local ETF artifacts unavailable")
    def test_frozen_v1_checkpoint_and_exact_control_features(self):
        seal = json.loads((DEFAULT/"freeze.json").read_text())
        checkpoint = DEFAULT/"frozen"/"B-42-25000.zip"
        self.assertEqual(digest(checkpoint),seal["checkpoint_digests"][checkpoint.name])
        self.assertEqual(frozen_feature_digest(),seal["feature_processor_digest"])
        model = PPO.load(checkpoint,device="cpu")
        fold = next(folds())
        prepared = build(fold,"Control")
        env = make_env(fold,"Control",prepared)
        base = PortfolioEnv(fold.history,prepared[1],start=fold.evaluation[0])
        features,_ = env.reset()
        baseline,_ = base.reset()
        np.testing.assert_array_equal(features,baseline)
        action,_=model.predict(features,deterministic=True)
        self.assertEqual(action.shape,(6,))

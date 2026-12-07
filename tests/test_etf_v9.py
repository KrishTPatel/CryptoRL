"""Leakage, predictive timing, and hybrid checkpoint verification."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

from cryptorl.etf.data import digest,write
from cryptorl.etf.env import INITIAL
from portfoliorl.v2.run import build,make_env
from portfoliorl.v8.training import ALGORITHMS,Configuration,checkpoint,restore
from portfoliorl.v9.hybrid import Profile,cache,make,matrix
from portfoliorl.v9.prediction import dataset,eligible,forecast,schedule,train_one
from portfoliorl.v9.training import fold_map


class V9Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fold = fold_map()["2015-16"]
        cls.prepared = build(cls.fold,"Control")
        cls.frame = cls.fold.train
        cls.data = dataset(cls.frame)
        torch.set_num_threads(1)

    def test_next_open_return_and_risk_label(self):
        t,h = 300,20
        frame = self.frame["SPY"]
        expected = frame.close.iloc[t+h]/frame.open.iloc[t+1]-1
        self.assertAlmostEqual(self.data.targets["return20"][t,0],expected)
        first = np.log(frame.close.iloc[t+1]/frame.open.iloc[t+1])
        later = np.diff(np.log(frame.close.iloc[t+1:t+h+1]))
        risk = np.sqrt(252/h*np.square(np.r_[first,later]).sum())
        self.assertAlmostEqual(self.data.targets["risk20"][t,0],risk)
        self.assertEqual(self.data.targets["loss20"][t,0],expected<-.05)
        self.assertTrue(np.isnan(self.data.targets["loss20"][-h:]).all())

    def test_purge_exact_maturity_for_long_targets(self):
        i = 580
        cutoff = self.frame.index[i]
        ids = eligible(self.data,cutoff,60)
        self.assertEqual(ids[-1]+60,i-1)
        after = eligible(self.data,self.frame.index[i+30],60,validation_end=cutoff)
        np.testing.assert_array_equal(ids,after)

    def test_future_changes_cannot_change_earlier_forecast(self):
        first,last,frozen = self.frame.index[550],self.frame.index[680],self.frame.index[640]
        x = self.frame.copy()
        for symbol in ("SPY","QQQ","TLT","GLD"):
            x.loc[x.index>last,(symbol,"close")] *= 1.3
            x.loc[x.index>last,(symbol,"open")] *= .7
            x.loc[x.index>last,(symbol,"volume")] *= 9
        original = schedule(self.data,"loss20","pooled500",first,last,frozen_at=frozen)
        changed = schedule(dataset(x),"loss20","pooled500",first,last,frozen_at=frozen)
        np.testing.assert_array_equal(original[1],changed[1])
        self.assertEqual(original[3],changed[3])
        for fit in original[3]:
            self.assertLess(fit["latest_label_maturity"],fit["fit_date"])
            self.assertLessEqual(fit["fit_date"],fit["prediction_first"])
        self.assertEqual(original[3][-1]["fit_date"],str(frozen.date()))
        self.assertEqual(original[3][-1]["prediction_last"],str(last.date()))
        fit_day = self.frame.index[650]
        shocked = self.frame.copy()
        shocked.loc[fit_day:,("SPY","close")] *= 1.12
        original_at,_,fit = forecast(self.data,"loss20","pooled500",fit_day,np.array([650]))
        perturbed_at,_,new_fit = forecast(dataset(shocked),"loss20","pooled500",fit_day,np.array([650]))
        self.assertEqual(new_fit["coefficients_sha256"],fit["coefficients_sha256"])
        self.assertNotEqual(float(original_at[0,0]),float(perturbed_at[0,0]))

    def test_training_only_scaler_and_hybrid_asset_order(self):
        x = np.arange(20,dtype=float).reshape(10,2)
        mean,scale,_ = train_one(x,np.linspace(-1,1,10),10,False)
        np.testing.assert_array_equal(mean,x.mean(axis=0))
        np.testing.assert_array_equal(scale,x.std(axis=0))
        profile = Profile((("loss20","absolute"),))
        probs = np.tile([.12,.25,.4,.09],(len(self.fold.history),1))
        values = matrix({"loss20":probs},profile)
        original = make_env(self.fold,"Control",self.prepared,training=True)
        env = make(self.fold,self.prepared,values,training=True)
        a,_ = env.reset(seed=42)
        b,_ = original.reset(seed=42)
        self.assertEqual(a.shape,(54,))
        np.testing.assert_array_equal(a[:50],b)
        np.testing.assert_allclose(a[-4:],(probs[0]-.5)*4)
        _,_,_,_,info = env.step(np.zeros(6))
        self.assertEqual(info["equity"],INITIAL)
        self.assertFalse(info["trades"])

    def test_prediction_cache_tampering(self):
        with TemporaryDirectory() as d:
            output = Path(d)
            file = output/"sample-predictions.npz"
            np.savez(file,dates=np.array(["2010-01-04"]))
            write(output/"prediction-manifest.json",{"folds":{"sample":{"sha256":digest(file),"fits":{}}}})
            self.assertEqual(cache(output,"sample")["dates"][0],"2010-01-04")
            cache.cache_clear()
            file.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError,"checksum"):
                cache(output,"sample")

    def test_hybrid_tqc_exact_resume(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            n = len(self.fold.history)
            values = np.linspace(-1,1,n,dtype=np.float32).reshape(-1,1)
            def env():
                return make(self.fold,self.prepared,values,training=True)
            args = Configuration("TQC",buffer=400,batch=16,warmup=64).options()
            model = ALGORITHMS["TQC"]("MlpPolicy",env(),seed=123,device="cpu",**args)
            model.learn(256,reset_num_timesteps=False)
            checkpoint(model,folder,256)
            model.learn(128,reset_num_timesteps=False)
            restored = restore("TQC",folder,256,env())
            restored.learn(128,reset_num_timesteps=False)
            for key,value in model.policy.state_dict().items():
                self.assertTrue(torch.equal(value,restored.policy.state_dict()[key]),key)
            np.testing.assert_array_equal(model.replay_buffer.observations,restored.replay_buffer.observations)
            np.testing.assert_array_equal(model._last_obs,restored._last_obs)

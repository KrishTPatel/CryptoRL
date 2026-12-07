"""Validation for V7 training-only diversity and checkpoint continuation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
import pandas as pd
from stable_baselines3.common.utils import set_random_seed
import torch

from cryptorl.etf.env import INITIAL, STANDARD
from portfoliorl.v2.features import market
from portfoliorl.v2.protocol import ARCH
from portfoliorl.v2.run import make_env
from portfoliorl.v4.training import MeasuredPPO, Settings
from cryptorl.etf.data import digest
from portfoliorl.v7.data import AUX, auxiliary_for_fold, block_path, verified
from portfoliorl.v7.environment import Design, DiversityEnv, regimes
from portfoliorl.v7.training import DiversityCapture, fold_map, paths, restore


class V7Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fold = fold_map()["2015-16"]
        cls.sources,cls.prepared = paths(Path("/nonexistent"),cls.fold.name,"original",0,False)
        torch.set_num_threads(1)

    def env(self,design):
        return DiversityEnv(self.sources,self.prepared[1],design)

    def test_control_paths_and_fixed_evaluation(self):
        candidate = self.env(Design())
        reference = make_env(self.fold,"Control",self.prepared,training=True)
        for seed in (42,123,456):
            a,_ = candidate.reset(seed=seed)
            b,_ = reference.reset(seed=seed)
            np.testing.assert_array_equal(a,b)
            for action in (np.ones(6),np.array([1,-1,-1,-1,-1,.6]),np.zeros(6)):
                a,*rest_a,info_a = candidate.step(action)
                b,*rest_b,info_b = reference.step(action)
                np.testing.assert_array_equal(a,b)
                self.assertEqual(rest_a,rest_b)
                self.assertEqual(info_a["equity"],info_b["equity"])
        test = make_env(self.fold,"Control",self.prepared)
        self.assertEqual(test.reset()[0].shape,(50,))
        self.assertEqual(test.cash,INITIAL)
        self.assertLess(test.dates[test.i],self.fold.evaluation[0])

    def test_episode_lengths_and_clock(self):
        for length in (63,126,252,504):
            env = self.env(Design(lengths=(length,),regime_strength=.5))
            env.reset(seed=123)
            first = env.i
            for step in range(length):
                _,_,terminated,truncated,info = env.step(np.zeros(6))
                self.assertFalse(terminated)
                self.assertEqual(truncated,step==length-1)
            self.assertEqual(env.i,first+length)
            self.assertLessEqual(info["date"],self.prepared[1]["fit_through"])
            self.assertEqual(info["equity"],INITIAL)
            self.assertFalse(info["trades"])

    def test_feasible_initial_positions_and_costs(self):
        cfg = Design(initial="dirichlet",costs=(.5,1.5),lengths=(63,126))
        first,second = self.env(cfg),self.env(cfg)
        np.testing.assert_array_equal(first.reset(seed=456)[0],second.reset(seed=456)[0])
        self.assertEqual(first.current,second.current)
        self.assertAlmostEqual(first.cash+first.shares@first.closes[first.i],INITIAL)
        np.testing.assert_allclose(first.shares*first.closes[first.i],first.basis)
        self.assertGreater(first.cash,0)
        self.assertEqual(first.fee,STANDARD[0]*first.current["cost"])
        _,_,_,_,entry = first.step(np.zeros(6))
        self.assertEqual(entry["costs"],0)
        self.assertEqual(entry["realized"],0)
        self.assertEqual(entry["cash"],first.cash)

    def test_regimes_are_prefix_stable(self):
        data = self.fold.train
        np.testing.assert_array_equal(regimes(data)[:400],regimes(data.iloc[:400]))

    def test_synthetic_joint_bar_and_causal_feature_generation(self):
        base = self.fold.train
        synthetic,indices = block_path(base,60,np.random.default_rng(7123))
        for field in ("open","high","low","close"):
            original = base.xs(field,axis=1,level=1).to_numpy()[indices]
            previous = base.xs("close",axis=1,level=1).to_numpy()[indices-1]
            generated = synthetic.xs(field,axis=1,level=1).to_numpy()[1:]
            denominator = synthetic.xs("close",axis=1,level=1).to_numpy()[:-1]
            np.testing.assert_allclose(original/previous,generated/denominator)
        np.testing.assert_allclose(market(synthetic,()).iloc[:400],market(synthetic.iloc[:400],()),equal_nan=True)

    def test_auxiliary_role_aliases_and_cutoff(self):
        original = self.fold.train
        auxiliary = original.rename(columns=dict(zip(("SPY","QQQ","TLT","GLD"),AUX)),level=0)
        cutoff = original.iloc[:-80]
        remapped = auxiliary_for_fold(auxiliary,cutoff)
        self.assertTrue(remapped.equals(cutoff))
        self.assertEqual(self.prepared[1]["fit_through"],str(original.index[-1].date()))

    def test_different_path_lengths_settle_without_using_original_array_bounds(self):
        real,features = self.sources["original"]
        synthetic,_ = block_path(real,60,np.random.default_rng(7))
        extended = real.copy()
        extended.index = extended.index - np.timedelta64(2000,"D")
        extended = pd.concat((extended,real))
        env = DiversityEnv({"original":(real,features),"auxiliary":(extended,market(extended,())),
                            "synthetic00":(synthetic,market(synthetic,()))},self.prepared[1],
                           Design(auxiliary="pretrain"))
        env.reset(seed=123)
        self.assertEqual(env.path,"auxiliary")
        env.last = len(extended)-1
        env.i = env.last-1
        observation,_,terminated,truncated,info = env.step(np.zeros(6))
        self.assertEqual(observation.shape,(50,))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["training_path"],"auxiliary")

    def test_data_provenance_rejects_content_change(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            frame = self.fold.train.iloc[:3]
            path = folder/"earlier.csv"
            frame.to_csv(path)
            metadata = {"sha256":digest(path),"rows":3,"first":str(frame.index[0].date()),
                        "last":str(frame.index[-1].date()),"sources":{}}
            (folder/"provenance.json").write_text(json.dumps({"datasets":{"earlier":metadata}}))
            self.assertEqual(len(verified(folder,"earlier")),3)
            path.write_text("bad")
            with self.assertRaisesRegex(ValueError,"digest differs"):
                verified(folder,"earlier")

    def test_exact_diversity_restart(self):
        spec = Design(lengths=(63,126),initial="templates",regime_strength=.5,costs=(.75,1.25),synthetic=1.)
        synthetic,_ = block_path(self.fold.train,60,np.random.default_rng(42))
        sources = {**self.sources,"synthetic00":(synthetic,market(synthetic,()))}
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            set_random_seed(42)
            options = Settings().options()
            model = MeasuredPPO("MlpPolicy",DiversityEnv(sources,self.prepared[1],spec),seed=42,
                                policy_kwargs={"net_arch":ARCH},**options)
            model.learn(1024,reset_num_timesteps=False,callback=DiversityCapture((512,1024),directory))
            original = model.get_env().envs[0].unwrapped
            resumed = restore(directory/"512",DiversityEnv(sources,self.prepared[1],spec))
            resumed.learn(512,reset_num_timesteps=False)
            env = resumed.get_env().envs[0].unwrapped
            self.assertEqual(env.current,original.current)
            self.assertEqual(env.decisions,1024)
            np.testing.assert_array_equal(resumed._last_obs,model._last_obs)
            for name,value in model.policy.state_dict().items():
                self.assertTrue(torch.equal(value,resumed.policy.state_dict()[name]),name)

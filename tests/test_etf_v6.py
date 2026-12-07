from pathlib import Path
import tempfile
import unittest

import gymnasium as gym
import numpy as np
import torch

from cryptorl.etf.data import DEFAULT,digest
from portfoliorl.v2.run import build,make_env
from portfoliorl.v4.diagnostics import equal_optimizer
from portfoliorl.v4.training import Capture,MeasuredPPO,Settings
from portfoliorl.v5.track_b import dev_folds
from portfoliorl.v6.architecture import AssetEncoder,GRID,Architecture
from portfoliorl.v6.training import MeasuredRecurrent,replay_policy,restore
import json


class V6Tests(unittest.TestCase):
    def test_shared_assets_and_portfolio_suffix(self):
        source=gym.spaces.Box(-np.inf,np.inf,(50,),np.float32)
        encoder=AssetEncoder(source,8,"shared")
        markets=torch.randn(3,10)
        portfolio=torch.randn(3,10)
        inputs=torch.cat((markets.repeat(1,4),portfolio),dim=1)
        result=encoder(inputs)
        self.assertEqual(result.shape,(3,42))
        torch.testing.assert_close(result[:,0:8],result[:,8:16])
        torch.testing.assert_close(result[:,-10:],portfolio)
        permuted=inputs.clone()
        permuted[:,:10]+=1
        changed=encoder(permuted)
        self.assertFalse(torch.allclose(changed[:,:8],result[:,:8]))
        torch.testing.assert_close(changed[:,8:],result[:,8:])
        self.assertEqual(sum(p.numel() for p in encoder.parameters()),88)

    def test_relational_outputs_have_fixed_asset_order(self):
        shape=gym.spaces.Box(-np.inf,np.inf,(50,),np.float32)
        inputs=torch.randn(7,50)
        for name,width in (("attention",74),("pooled",90),("independent",74)):
            encoder=AssetEncoder(shape,16,name)
            values=encoder(inputs)
            self.assertEqual(tuple(values.shape),(7,width))
            torch.testing.assert_close(values[:,64:74],inputs[:,40:50])
            if name=="attention":
                self.assertEqual(tuple(encoder.identity.shape),(4,16))
                self.assertEqual(encoder.attention.dropout,0.)

    def test_probability_and_l2_leave_density_unchanged(self):
        from stable_baselines3.common.policies import ActorCriticPolicy
        obs=gym.spaces.Box(-np.inf,np.inf,(50,),np.float32)
        act=gym.spaces.Box(-1,1,(6,),np.float32)
        architecture=Architecture((16,),decay=.001)
        model=ActorCriticPolicy(obs,act,lambda _:3e-4,**architecture.kwargs())
        source=torch.randn(10,50)
        choices,value,logs=model(source)
        actual_values,actual_logs,entropy=model.evaluate_actions(source,choices)
        torch.testing.assert_close(actual_logs,logs)
        torch.testing.assert_close(actual_values,value)
        self.assertTrue(torch.isfinite(entropy).all())
        self.assertEqual(model.optimizer.param_groups[0]["weight_decay"],.001)

    @unittest.skipUnless((DEFAULT/"freeze.json").is_file(),"Local ETF artifacts unavailable")
    def test_recurrent_restore_and_masks(self):
        torch.set_num_threads(1)
        fold=dev_folds()["2015-16"]
        spec=build(fold,"Control")
        def training():
            return make_env(fold,"Control",spec,training=True)
        model=MeasuredRecurrent("MlpLstmPolicy",training(),seed=42,n_steps=256,batch_size=128,n_epochs=2,
                                policy_kwargs=GRID["LSTM16"].kwargs(),device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            model.learn(768,reset_num_timesteps=False,callback=Capture((256,768),folder))
            resumed=restore(folder/"256",training(),True)
            branch=folder/"resume"
            branch.mkdir()
            resumed.learn(512,reset_num_timesteps=False,callback=Capture((768,),branch))
            self.assertTrue(equal_optimizer(model.policy.state_dict(),resumed.policy.state_dict()))
            self.assertTrue(equal_optimizer(model.policy.optimizer.state_dict(),resumed.policy.optimizer.state_dict()))
            env=make_env(fold,"Control",spec)
            obs,_=env.reset()
            _,state=model.predict(obs,episode_start=np.array([True]),deterministic=True)
            fresh,_=model.predict(obs,episode_start=np.array([True]),deterministic=True)
            reset,_=model.predict(obs,state=state,episode_start=np.array([True]),deterministic=True)
            np.testing.assert_array_equal(fresh,reset)

    @unittest.skipUnless((DEFAULT/"freeze.json").is_file(),"Local ETF artifacts unavailable")
    def test_real_frozen_policy_compatibility(self):
        seal=json.loads((DEFAULT/"freeze.json").read_text())
        k=seal["selection"]["models"][0]+".zip"
        path=DEFAULT/"frozen"/k
        self.assertEqual(digest(path),seal["checkpoint_digests"][k])
        model=MeasuredPPO.load(path,device="cpu")
        self.assertEqual(model.observation_space.shape,(50,))
        self.assertEqual(model.action_space.shape,(6,))
        first,_=model.predict(np.zeros(50,dtype=np.float32),deterministic=True)
        second,_=model.predict(np.zeros(50,dtype=np.float32),deterministic=True)
        np.testing.assert_array_equal(first,second)

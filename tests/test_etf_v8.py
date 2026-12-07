"""Off-policy financial interface and continuation regression tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from portfoliorl.v2.run import build, make_env
from portfoliorl.v8.training import ALGORITHMS, Configuration, checkpoint, critic_probe, restore, temperature, fold_map


class V8Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.fold = fold_map()["2015-16"]
        cls.prepared = build(cls.fold,"Control")

    def env(self):
        return make_env(self.fold,"Control",self.prepared,training=True)

    def model(self,family,env,entropy="auto_0.1"):
        cfg = Configuration(family,batch=16,buffer=512,warmup=64,entropy=entropy)
        return ALGORITHMS[family]("MlpPolicy",env,seed=123,device="cpu",**cfg.options())

    def test_action_scaling_and_financial_behaviors(self):
        requests = [
            ([-.7,-.7,-.7,-.7,.8,0.],"hold"),
            ([.8,-.7,-.7,-.7,-.7,.5],"partial"),
            ([0.,0.,0.,0.,0.,.6],"diversified"),
            ([-.7,-.7,-.7,-.7,.8,1.],"liquidate")]
        for family in ALGORITHMS:
            env = self.env()
            model = self.model(family,env)
            obs,_ = env.reset(seed=123)
            for action,name in requests:
                action = np.asarray(action,dtype=np.float32)
                env_action = model.policy.unscale_action(action)
                np.testing.assert_allclose(model.policy.scale_action(env_action),action,atol=1e-7)
                _,_,_,_,info = env.step(env_action)
                self.assertGreaterEqual(info["cash"],0)
                self.assertGreaterEqual(min(info["shares"]),0)
                if name=="hold":
                    self.assertFalse(info["trades"])
                if name=="partial":
                    self.assertGreater(info["shares"][0],0)
                    self.assertGreater(info["cash"],0)
                if name=="diversified":
                    self.assertTrue(all(info["shares"]))
                if name=="liquidate":
                    self.assertLess(max(info["shares"]),1e-7)
            np.testing.assert_array_equal(model.predict(obs,deterministic=True)[0],model.predict(obs,deterministic=True)[0])

    def test_exact_resume_replay_and_target_updates(self):
        for family in ALGORITHMS:
            with self.subTest(family=family), TemporaryDirectory() as directory:
                folder = Path(directory)
                model = self.model(family,self.env())
                baseline = {k:v.clone() for k,v in model.critic_target.state_dict().items()}
                model.learn(256,reset_num_timesteps=False)
                checkpoint(model,folder,256)
                model.learn(128,reset_num_timesteps=False)
                resumed = restore(family,folder,256,self.env())
                resumed.learn(128,reset_num_timesteps=False)
                self.assertEqual(model.num_timesteps,resumed.num_timesteps)
                self.assertEqual(model._n_updates,resumed._n_updates)
                for network in (model.actor,model.critic):
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in network.parameters()))
                for key,value in model.policy.state_dict().items():
                    self.assertTrue(torch.equal(value,resumed.policy.state_dict()[key]),key)
                self.assertTrue(any(not torch.equal(value,baseline[key]) for key,value in model.critic_target.state_dict().items()))
                replay,resumed_replay = model.replay_buffer,resumed.replay_buffer
                for key in ("observations","next_observations","actions","dones","timeouts","dates","sampled"):
                    np.testing.assert_array_equal(getattr(replay,key),getattr(resumed_replay,key))
                self.assertTrue((replay.dates[:384]<20150101).all())
                slot = int(np.flatnonzero(replay.timeouts[:384,0])[0])
                self.assertEqual(float(replay._get_samples(np.array([slot])).dones[0,0]),0.)
                self.assertLessEqual(np.abs(replay.actions[:384]).max(),1.)
                np.testing.assert_array_equal(model._last_obs,resumed._last_obs)
                cached = resumed.get_env().envs[0].unwrapped
                np.testing.assert_array_equal(resumed._last_obs[0],cached.observation())
                if family!="TD3":
                    self.assertTrue(torch.equal(temperature(model),temperature(resumed)))
                    self.assertNotAlmostEqual(float(temperature(model)),.1,places=5)
                critic = critic_probe(model)
                self.assertTrue(np.isfinite(critic["bellman_rmse"]))
                if family=="TQC":
                    self.assertEqual(model.critic.quantiles_total,30)

    def test_fixed_temperature_and_td3_exploration(self):
        model = self.model("SAC",self.env(),entropy=.015)
        model.learn(128)
        self.assertIsNone(model.ent_coef_optimizer)
        self.assertAlmostEqual(float(temperature(model)),.015)
        td3 = self.model("TD3",self.env())
        td3.learn(128)
        _,stored = td3._sample_action(0,td3.action_noise)
        _,quiet = td3._sample_action(0,None)
        self.assertFalse(np.array_equal(stored,quiet))

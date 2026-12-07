"""V10 causal ensemble composition and frozen-policy compatibility."""
import unittest
import numpy as np
import torch

from portfoliorl.v2.run import make_env
from portfoliorl.v10.ensemble import Config,causal_weights,combine,normalize,proposals,rollout
from portfoliorl.v10.inventory import archived,context,policy


class EnsembleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.fold,cls.prepared = context("2015-16")

    def env(self,cost=1):
        return make_env(self.fold,"Control",self.prepared,cost=cost)

    def test_proposals_and_mean_equivalent_at_any_open(self):
        current = np.array([.2,.3,.1,.1,.3])
        markers = np.array([[1,-1,-1,-1,-1,.4],[-1,1,-1,-1,-1,.7],[-1,-1,-1,-1,1,-.5]])
        targets,intensity = proposals(markers)
        marginal,strength,desired,_ = combine(current,targets,intensity,[2,1,1])
        weights = normalize([2,1,1])
        np.testing.assert_allclose(current+strength*(marginal-current),weights@desired,atol=1e-13)
        after_gap = np.array([.25,.26,.09,.1,.3])
        np.testing.assert_allclose(strength*(marginal-after_gap),weights@(intensity[:,None]*(targets-after_gap)),atol=1e-13)
        self.assertEqual(intensity[-1],0.)
        with self.assertRaisesRegex(ValueError,"weights"):
            normalize((1,-1))

    def test_conflict_and_exact_unanimous_hold(self):
        current = np.array([.5,.5,0,0,0])
        targets = np.array([[1.,0,0,0,0],[0,1.,0,0,0]])
        for method in ("mean","median","consensus"):
            t,i,_,_ = combine(current,targets,np.array([0.,0.]),[1,1],method)
            np.testing.assert_array_equal(t,current)
            self.assertEqual(i,0.)
        target,intensity,_,agreement = combine(current,targets,np.ones(2),[1,1],"consensus")
        np.testing.assert_array_equal(target,current)
        self.assertEqual(intensity,0.)
        self.assertEqual(agreement,0.)

    def test_consolidated_cost_and_full_liquidation(self):
        raw = np.array([[1,-1,-1,-1,-1,.8],[-1,1,-1,-1,-1,.4]])
        env = self.env()
        expected = self.env()
        env.reset()
        expected.reset()
        t,i = proposals(raw)
        current = np.array([0.,0,0,0,1.])
        target,amount,_,_ = combine(current,t,i,[1,1])
        _,_,_,_,actual = env.rebalance(target,amount)
        _,_,_,_,single = expected.rebalance(np.array([2/3,1/3,0,0,0]),.6)
        self.assertAlmostEqual(actual["equity"],single["equity"])
        self.assertAlmostEqual(actual["costs"],single["costs"])
        cash,intensity = proposals(np.array([[-1,-1,-1,-1,1,1]]))
        _,_,_,_,sold = env.rebalance(cash[0],intensity[0])
        self.assertGreater(len(sold["trades"]),0)
        self.assertLess(max(sold["shares"]),1e-7)
        self.assertGreater(sold["cash"],0.)

    def test_shared_observation_and_replay_reproducibility(self):
        received = [[],[]]
        def actor(index):
            def predict(obs):
                received[index].append(obs.copy())
                return np.array([1.,-1,-1,-1,-1,.25]) if index==0 else np.array([-1,1.,-1,-1,-1,.5])
            return predict
        cfg = Config(("one","two"),(.5,.5))
        m = {"one":[("one:42",actor(0))],"two":[("two:42",actor(1))]}
        a = rollout(self.env(),cfg,m)
        self.assertEqual(len(received[0]),len(self.fold.evaluation))
        np.testing.assert_array_equal(received[0],received[1])
        self.assertGreater(received[0][1][40],0.)
        self.assertGreater(a["metrics"]["consecutive_rebalances"],.9)
        b = rollout(self.env(),cfg,m)
        self.assertEqual(a,b)

    def test_causal_shadow_inputs(self):
        base = (.5,.5)
        settled = np.tile([.01,-.01],(25,1))
        future = np.r_[settled,np.tile([-.25,.25],(10,1))]
        np.testing.assert_array_equal(causal_weights(base,settled),causal_weights(base,future[:25]))
        self.assertGreater(causal_weights(base,settled)[0],.5)
        self.assertLess(causal_weights(base,future)[0],.5)
        np.testing.assert_array_equal(causal_weights(base,settled[:20]),base)

    def test_verified_checkpoint_apis_and_fold_calendar(self):
        for family in ("PPO250","TQC100","SAC100"):
            model,actor = policy(family,42,self.fold.name)
            env = self.env()
            obs,_ = env.reset()
            np.testing.assert_array_equal(actor(obs),model.predict(obs,deterministic=True)[0])
            result = rollout(env,Config((family,),(1.,)),{family:[(f"{family}:42",actor)]})
            archive = archived(family,42,self.fold.name,1)
            self.assertEqual([r["date"] for r in result["replay"]],self.fold.evaluation.strftime("%Y-%m-%d").tolist())
            np.testing.assert_allclose([r["equity"] for r in result["replay"]],
                                       [r["equity"] for r in archive["replay"]],rtol=0,atol=3e-5)

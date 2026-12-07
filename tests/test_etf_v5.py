import tempfile
import unittest
from pathlib import Path
from dataclasses import replace

import numpy as np
import torch

from cryptorl.etf.data import DEFAULT
from portfoliorl.v2.run import build
from portfoliorl.v4.diagnostics import equal_optimizer
from portfoliorl.v4.training import MeasuredPPO,Settings,resume
from portfoliorl.v5.actions import GatePolicy,HybridGate,NAMES,WIDTH,policy_target,stick_weights
from portfoliorl.v5.track_b import ActionCapture,dev_folds,wrapper
from portfoliorl.v5.track_a import BUDGETS,should_extend


class V5Tests(unittest.TestCase):
    def test_all_action_targets_feasible_and_hold_exact(self):
        rng=np.random.default_rng(42)
        for name in NAMES:
            for _ in range(80):
                weights = rng.dirichlet(np.ones(5))
                action = rng.normal(size=WIDTH[name])
                target,intensity=policy_target(name,weights,action)
                self.assertAlmostEqual(target.sum(),1.)
                self.assertTrue((target>=0).all())
                self.assertTrue(0<=intensity<=1)
                action[-1]=0
                _,value=policy_target(name,weights,action)
                self.assertEqual(value,0)

    def test_all_allocation_vertices_reachable(self):
        rng=np.random.default_rng(52)
        weights=rng.dirichlet(np.ones(5))
        for index in range(5):
            vertex=np.eye(5)[index]
            codes=np.full(4,-1.)
            if index<4:
                codes[index]=1
            actions={"Increment":np.r_[vertex-weights,1],"Gate":np.r_[vertex,1,1],
                     "Transfer":np.r_[weights,vertex,1],"Stick":np.r_[codes,1]}
            for name,decision in actions.items():
                target,intensity=policy_target(name,weights,decision)
                np.testing.assert_allclose(target,vertex,atol=1e-12)
                self.assertEqual(intensity,1)
        np.testing.assert_allclose(stick_weights(np.zeros(4)),np.full(5,.2))

    def test_joint_gate_probability_and_gradient(self):
        torch.manual_seed(8)
        loc=torch.randn(12,7,requires_grad=True)
        std=torch.zeros(6,requires_grad=True)
        dist=HybridGate().proba_distribution(loc,std)
        actions=dist.sample().detach()
        self.assertEqual(actions.shape,(12,7))
        self.assertTrue(((actions[:,-1]==0)|(actions[:,-1]==1)).all())
        likelihood=dist.log_prob(actions)
        manual=dist.distribution.log_prob(actions[:,:6]).sum(-1)+dist.gate.log_prob(actions[:,-1:]).sum(-1)
        torch.testing.assert_close(manual,likelihood)
        self.assertEqual(dist.entropy().shape,(12,))
        (-likelihood.mean()).backward()
        self.assertTrue(torch.isfinite(loc.grad).all() and torch.isfinite(std.grad).all())

    @unittest.skipUnless((DEFAULT/"freeze.json").is_file(),"Local ETF artifacts unavailable")
    def test_hybrid_checkpoint_exact_resume(self):
        torch.set_num_threads(1)
        fold=dev_folds()["2015-16"]
        spec=build(fold,"Control")
        settings=replace(Settings(),n_steps=256,n_epochs=2)
        def env():
            return wrapper(fold,spec,"Gate",train=True)
        baseline=MeasuredPPO(GatePolicy,env(),seed=42,device="cpu",**settings.options())
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            baseline.learn(768,reset_num_timesteps=False,callback=ActionCapture((256,768),root))
            branch=root/"resumed"
            branch.mkdir()
            resumed=resume(root/"256",env())
            resumed.learn(512,reset_num_timesteps=False,callback=ActionCapture((768,),branch))
            self.assertTrue(equal_optimizer(resumed.policy.state_dict(),baseline.policy.state_dict()))
            self.assertTrue(equal_optimizer(resumed.policy.optimizer.state_dict(),baseline.policy.optimizer.state_dict()))

    def test_rollout_budgets_and_aggregate_stop(self):
        self.assertTrue(all(budget%512==0 for budget in BUDGETS))
        base = [{"seed":seed,"fold":fold,"scores":{"1":{"sharpe":.5,"cagr":.05,"allocation":{"USD":.4}}},
                 "training":{"last_rollout":{"approx_kl":.02}}}
                for fold in ("2015-16","2017-18") for seed in (42,123,456)]
        degraded = [{**row,"scores":{"1":{"sharpe":.45,"cagr":.04,"allocation":{"USD":.4}}}} for row in base]
        self.assertFalse(all(should_extend(base,degraded).values()))
        self.assertIsInstance(should_extend(base,degraded)["seeds"],bool)

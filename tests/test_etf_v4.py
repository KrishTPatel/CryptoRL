from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cryptorl.etf.data import DEFAULT
from portfoliorl.v2.protocol import PROMOTION as V2_PROMOTION
from portfoliorl.v2.run import build, make_env
from portfoliorl.v4.diagnostics import equal_optimizer
from portfoliorl.v4.financial import exposure_target
from portfoliorl.v4.search import EARLY, PROMOTION, checkpoint_choice, combine, fixed
from portfoliorl.v4.training import A_BUDGETS, SCREEN, SCHEDULE_HORIZON, Capture, MeasuredPPO, Schedule, Settings, fold_map, horizon, resume


class V4Tests(unittest.TestCase):
    def test_economic_horizons(self):
        stats=horizon(.995,.95)
        self.assertAlmostEqual(stats["discount_horizon"],200.)
        self.assertAlmostEqual(stats["gae_horizon"],1/(1-.995*.95))
        self.assertAlmostEqual(.995**stats["discount_half_life"],.5)
        self.assertAlmostEqual((.995*.95)**stats["gae_half_life"],.5)

    def test_schedule_uses_registered_clock_independent_of_extension(self):
        schedule=Schedule(.0003,.1)
        self.assertAlmostEqual(schedule(1),.0003)
        self.assertAlmostEqual(schedule(0),.00003)
        class Model:
            pass
        proxy=Model()
        for limit in (100352,250880,500736):
            MeasuredPPO._update_current_progress_remaining(proxy,100352,limit)
            self.assertAlmostEqual(proxy._current_progress_remaining,1-100352/SCHEDULE_HORIZON)

    def test_registration_configuration_and_shared_rollout_alignment(self):
        self.assertEqual(PROMOTION,V2_PROMOTION)
        self.assertEqual(fixed(),fixed())
        for config in fixed().values():
            config.validate(SCREEN)
        for rollout in (256,512,1024):
            replace(Settings(),n_steps=rollout).validate(A_BUDGETS)
        with self.assertRaises(ValueError):
            replace(Settings(),n_steps=256,batch_size=100).validate(SCREEN)

    def test_combined_draw_reproducible_and_unique(self):
        options=fixed()
        rows=[{"name":key,"fold":fold,"seed":42,"budget":SCREEN[-1],
               "training":{"last_rollout":{"approx_kl":.01,"clip_fraction":.1}},
               "scores":{"1":{"allocation":{"USD":.2},"sharpe":i/100,"cagr":.05}}}
              for i,key in enumerate(options) for fold in EARLY]
        first=combine(options,rows)
        self.assertEqual(first,combine(options,rows))
        self.assertEqual(len(first),20)
        self.assertEqual(len({shape[0] for shape in first.values()}),20)

    def test_checkpoint_selection_ignores_single_best_seed_and_last_fold(self):
        rows=[]
        for budget, early in ((100352,[.1,.9,.2]),(250880,[.5,.5,.5])):
            for fold in (*EARLY,"2019-21"):
                for seed,value in zip((42,123,456),early):
                    rows.append({"name":"trial","seed":seed,"fold":fold,"budget":budget,
                                 "training":{"last_rollout":{"approx_kl":.01,"clip_fraction":.1}},
                                 "scores":{"1":{"sharpe":100 if fold=="2019-21" and budget==100352 else value,
                                                "cagr":.1,"allocation":{"USD":.2}}}})
        self.assertEqual(checkpoint_choice(rows,"trial",[100352,250880]),250880)

    def test_static_exposure_solution_matches_marks(self):
        path=np.array([[1.,1.2,1.],[1.3,1.1,1.],[.9,1.2,1.]])
        desired=np.array([.3,.4,.3])
        result=exposure_target(path,desired)
        allocations=path*result
        np.testing.assert_allclose((allocations/allocations.sum(axis=1,keepdims=True)).mean(axis=0),desired,
                                   rtol=0,atol=1e-9)

    @unittest.skipUnless((DEFAULT/"freeze.json").is_file(),"Local frozen ETF artifacts unavailable")
    def test_exact_checkpoint_continuation_preserves_trajectory(self):
        torch.set_num_threads(1)
        fold=fold_map()["2015-16"]
        prepared=build(fold,"Control")
        settings=replace(Settings(),n_steps=256,n_epochs=2,schedule="floor")
        env=make_env(fold,"Control",prepared,training=True)
        baseline=MeasuredPPO("MlpPolicy",env,seed=42,device="cpu",**settings.options())
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            baseline.learn(768,reset_num_timesteps=False,callback=Capture((256,768),path))
            part=path/"branch"
            part.mkdir()
            new=resume(path/"256",make_env(fold,"Control",prepared,training=True))
            new.learn(512,reset_num_timesteps=False,callback=Capture((768,),part))
            self.assertEqual(new.num_timesteps,768)
            self.assertTrue(equal_optimizer(new.policy.state_dict(),baseline.policy.state_dict()))
            self.assertTrue(equal_optimizer(new.policy.optimizer.state_dict(),baseline.policy.optimizer.state_dict()))

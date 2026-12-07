import unittest

import numpy as np

from cryptorl.etf.data import DEFAULT
from portfoliorl.v2.protocol import PROMOTION as V2_PROMOTION, folds
from portfoliorl.v2.run import build, make_env
from portfoliorl.v3.rewards import Reward, RewardEnv
from portfoliorl.v3.run import CONTROL, FAMILIES, PROMOTION, isolated


class V3RewardTests(unittest.TestCase):
    def test_downside_and_second_moment_are_distinct(self):
        reward = Reward(.1, .2, .3, .4)
        negative = reward.penalties(-2)
        positive = reward.penalties(2)
        self.assertAlmostEqual(negative[0],.6)
        self.assertEqual(positive[0],0)
        self.assertEqual(negative[1],positive[1])
        self.assertAlmostEqual(positive[1],1.6)

    def test_screen_changes_one_field_and_preserves_promotion(self):
        centers = {"turnover":CONTROL.turnover,"drawdown":16.,"downside":.15,"second_moment":.3}
        configs = isolated(centers)
        self.assertEqual(len(configs),13)
        for name,terms in configs.items():
            for field in FAMILIES.values():
                if field!=FAMILIES[name[0]]:
                    self.assertEqual(getattr(terms,field),getattr(CONTROL,field))
        self.assertEqual(configs["T0"].turnover,0)
        self.assertEqual(PROMOTION,V2_PROMOTION)

    @unittest.skipUnless((DEFAULT/"freeze.json").is_file(),"Local ETF data unavailable")
    def test_reward_only_changes_no_observation_or_execution(self):
        fold = next(folds())
        features,norm,_ = build(fold,"Control")
        control = make_env(fold,"Control",(features,norm,None))
        terms = Reward(CONTROL.turnover,12.,.2,.15)
        shaped = RewardEnv(fold.history,features,norm,terms=terms,start=fold.evaluation[0])
        a,_=control.reset()
        b,_=shaped.reset()
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a.shape,(50,))
        rng=np.random.default_rng(13)
        for step in range(30):
            action = rng.uniform(-1,1,6) if step%2 else np.zeros(6)
            a,r,_,_,base = control.step(action)
            b,s,_,_,extra = shaped.step(action)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(base["date"],extra["date"])
            for field in ("equity","cash","trades","turnover","weights","costs","base"):
                self.assertEqual(base[field],extra[field])
            expected = 12.*extra["drawdown_increment"]+.2*max(0.,-base["base"])+.15*base["base"]**2
            self.assertAlmostEqual(r-s,expected)

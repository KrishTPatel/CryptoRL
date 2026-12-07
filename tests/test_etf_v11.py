"""V11 verification with synthetic seals and permitted development bars."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from cryptorl.etf.data import digest,write
from portfoliorl.v2.run import build
from portfoliorl.v10.inventory import policy
from portfoliorl.v8.training import fold_map
from portfoliorl.v11.analysis import bootstrap,circular_indices,daily,gates
from portfoliorl.v11.evaluate import consume,env_for,replay
from portfoliorl.v11.protocol import EXPECTED,authorization,locked,verify_reserve


class V11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.fold = fold_map()["2015-16"]
        cls.features,cls.normalizer,_ = build(cls.fold,"Control")
        cls.item = {"cohort":"PPO250","normalizer":cls.normalizer,"reward":[.1152814100828903,0.]}

    def make(self,cost=1,frame=None,features=None):
        return env_for(self.fold.history if frame is None else frame,
                       self.features if features is None else features,self.item,cost,self.fold.evaluation[0])

    def test_authorization_is_explicit_and_etf_only(self):
        with TemporaryDirectory() as n:
            brief = Path(n)/"brief.txt"
            brief.write_text("The user authorizes one-time evaluation. The Bitcoin reserve must remain sealed.")
            with self.assertRaises(PermissionError):
                authorization(brief,"wrong")
            self.assertEqual(authorization(brief,"authorized-v11-etf-only"),digest(brief))
            brief.write_text("Bitcoin evaluation")
            with self.assertRaises(PermissionError):
                authorization(brief,"authorized-v11-etf-only")

    def test_manifest_and_protocol_tamper(self):
        with TemporaryDirectory() as n:
            directory = Path(n)
            files = {}
            for symbol in ("SPY","QQQ","TLT","GLD"):
                file = directory/f"{symbol}.json"
                file.write_text("{}")
                files[file.name] = digest(file)
            manifest = directory/"manifest.json"
            write(manifest,{**EXPECTED,"files":files})
            (directory/"manifest.sha256").write_text(digest(manifest))
            self.assertEqual(verify_reserve(directory)[0]["sessions_per_symbol"],229)
            (directory/"SPY.json").write_text("corrupt")
            with self.assertRaisesRegex(ValueError,"payload"):
                verify_reserve(directory)
            protocol = directory/"frozen-protocol.json"
            write(protocol,{"locked":True})
            (directory/"frozen-protocol.sha256").write_text(digest(protocol))
            self.assertTrue(locked(directory)[0]["locked"])
            write(protocol,{"locked":False})
            with self.assertRaisesRegex(ValueError,"digest"):
                locked(directory)

    def test_reference_counts_unique_seeds(self):
        reference = [{"cohort":"PPO250","seed":s,"cost":cost,
                      "metrics":{"net_return":.1 if s==42 else -.01,"cagr":.1,"sharpe":.5}}
                     for s in (42,123,456) for cost in (1,2)]
        comparator = {c:{"cagr":0.,"sharpe":0.} for c in (1,2)}
        checks = gates(reference,reference,[],{},comparator,{"success":{"challenger_gates":{}}})
        self.assertFalse(checks["positive_seed_count"])

    def test_consumption_is_exclusive(self):
        with TemporaryDirectory() as n:
            directory = Path(n)
            spec = {"reserve_manifest_sha256":"fixture","reserve_asset_sha256":{}}
            first = consume(directory,"protocol",spec)
            self.assertFalse(first["completed"])
            self.assertIn("consumed",first["state"])
            with self.assertRaises(FileExistsError):
                consume(directory,"protocol",spec)

    def test_warmup_prefix_causality_and_ledger_isolation(self):
        from portfoliorl.v2.features import market
        data = self.fold.history.copy()
        data.loc[data.index>self.fold.evaluation[0],("SPY","close")] *= .8
        a = self.make()
        b = self.make(frame=data,features=market(data,()))
        np.testing.assert_array_equal(a.reset()[0],b.reset()[0])
        a.step(np.array([1,-1,-1,-1,-1,1.]))
        self.assertEqual(b.cash,10000)
        self.assertEqual(float(b.shares.sum()),0.)
        self.assertEqual(str(a.dates[a.i].date()),str(self.fold.evaluation[0].date()))

    def test_benchmark_costs_and_contribution_reconcile(self):
        results = [replay(self.make(c),name="SPY buy and hold") for c in (0,1,2)]
        for row in results:
            m = row["metrics"]
            self.assertAlmostEqual(sum(m["attribution"].values()),m["ending_equity"]-10000)
            self.assertEqual(m["trades"],1)
            self.assertEqual(row["replay"][0]["cash"]>=0,True)
        self.assertEqual(results[0]["metrics"]["costs"],0.)
        self.assertGreater(results[1]["metrics"]["net_return"],results[2]["metrics"]["net_return"])
        self.assertEqual([r["date"] for r in results[0]["replay"]],[r["date"] for r in results[2]["replay"]])

    def test_development_determinism_and_paired_bootstrap(self):
        model,_ = policy("PPO250",42,self.fold.name)
        a,b = (replay(self.make(),model=model) for _ in range(2))
        self.assertEqual(a,b)
        returns = daily(a["replay"])
        x = circular_indices(len(returns),20,50,110229)
        np.testing.assert_array_equal(x,circular_indices(len(returns),20,50,110229))
        self.assertEqual(bootstrap(returns,returns,x,.95)["annualized_sharpe"],[0.,0.])

"""Verify policy-to-execution action identity on permitted historical bars."""
import numpy as np
import torch

from cryptorl.etf.data import write
from portfoliorl.v2.run import build,make_env
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import MeasuredPPO
from portfoliorl.v8.study import OUTPUT
from portfoliorl.v8.training import ALGORITHMS,PILOT,fold_map


def run(output=OUTPUT):
    torch.set_num_threads(1)
    fold = fold_map()["2015-16"]
    prepared = build(fold,"Control")
    requests = (("hold",[-.7,-.7,-.7,-.7,.8,0.]),
                ("long-asset-partial",[.8,-.7,-.7,-.7,-.7,.5]),
                ("diversified-partial",[0.,0.,0.,0.,0.,.6]),
                *((f"hold-{j}",[-.7,-.7,-.7,-.7,.8,-.25]) for j in range(5)),
                ("full-liquidation",[-.7,-.7,-.7,-.7,.8,1.]))
    results = {}
    for family in ("PPO",*ALGORITHMS):
        root,name,budget,algorithm = (V4,"Control",25600,MeasuredPPO) if family=="PPO" else (
            output,f"{family}-base",PILOT,ALGORITHMS[family])
        path = root/"runs"/name/"seed42-2015-16"/f"{budget}.zip"
        if not path.exists():
            continue
        model = algorithm.load(path,device="cpu")
        env = make_env(fold,"Control",prepared,training=True)
        env.reset(seed=42)
        traces = []
        for label,request in requests:
            signals = np.asarray(request,dtype=np.float32)
            if family=="PPO":
                projected = signals
                stored_error = None
            else:
                projected = model.policy.unscale_action(signals)
                stored_error = float(np.abs(model.policy.scale_action(projected)-signals).max())
                if stored_error>1e-7:
                    raise ValueError("Off-policy action round-trip exceeded float32 error")
            _,_,_,_,m = env.step(projected)
            if (label.startswith("hold") and m["trades"] or
                label=="full-liquidation" and np.max(m["shares"])>1e-7):
                raise ValueError("Original financial action behavior changed")
            traces.append({"behavior":label,"action":m["action"],"replay_roundtrip_error":stored_error,
                           "intensity":m["intensity"],"target":m["target"],"shares":m["shares"],
                           "cash":m["cash"],"actual_fills":len(m["trades"]),"equity":m["equity"]})
        results[family] = traces
    write(output/"action-audit.json",results)


if __name__=="__main__":
    run()

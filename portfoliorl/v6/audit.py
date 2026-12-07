"""Audit the frozen architecture using causal V4 incumbent observation paths."""

import gzip
import json
from math import sqrt

import numpy as np
import torch

from cryptorl.etf.data import DEFAULT,digest,write
from cryptorl.etf.env import project
from portfoliorl.v2.run import build,make_env
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import MeasuredPPO
from portfoliorl.v5.track_b import dev_folds
from portfoliorl.v6.study import OUTPUT
from portfoliorl.v6.training import MeasuredRecurrent,parameter_counts


def probe(fold,model,records):
    spec=build(fold,"Control")
    env=make_env(fold,"Control",spec)
    current,_=env.reset()
    obs=[]
    rewards=[]
    for row in records:
        obs.append(current)
        current,reward,_,_,actual=env.step(row["action"])
        if abs(actual["equity"]-row["equity"])>1e-8:
            raise ValueError("Architecture audit changed the incumbent replay")
        rewards.append(reward)
    vec=torch.as_tensor(np.asarray(obs),dtype=torch.float32)
    policy=model.policy
    activations={}
    with torch.no_grad():
        values=policy.predict_values(vec).flatten().numpy()
        for label,network in (("actor",policy.mlp_extractor.policy_net),("critic",policy.mlp_extractor.value_net)):
            current=vec
            internal=[]
            for layer in network:
                current=layer(current)
                if isinstance(layer,torch.nn.Tanh):
                    matrix=current.numpy()
                    active=np.std(matrix,axis=0)>1e-8
                    corr=np.corrcoef(matrix[:,active],rowvar=False)
                    pairs=np.triu_indices(int(active.sum()),1)
                    internal.append({"fraction_abs_above_095":float((np.abs(matrix)>.95).mean()),
                        "near_constant_units":int((~active).sum()),
                        "correlation_abs_above_09":float((abs(corr[pairs])>.9).mean()),
                        "effective_rank":float(np.linalg.matrix_rank(matrix-matrix.mean(axis=0)))})
            activations[label]=internal
        means=policy.get_distribution(vec).distribution.mean.numpy()
        targets=np.array([project(a[:-1].clip(-1,1)) for a in means])
        intensity=means[:,-1].clip(0,1)
        sensitivity={}
        for i,name in enumerate(env.symbols):
            altered=vec.clone()
            altered[:,10*i:10*(i+1)]=0.
            changed=policy.get_distribution(altered).distribution.mean.numpy()
            compare=np.array([project(a[:-1].clip(-1,1)) for a in changed])
            new=changed[:,-1].clip(0,1)
            sensitivity[name]={"mean_target_l1":float(np.abs(compare-targets).sum(axis=1).mean()),
                               "mean_intensity_change":float(np.abs(new-intensity).mean()),
                               "exact_hold_flip":float(np.mean((intensity==0)!=(new==0)))}
    # Discounted rewards actually observed in independent, deterministic dev replay.
    realized=np.zeros(len(rewards))
    accumulator=0.
    for i,reward in reversed(list(enumerate(rewards))):
        accumulator=reward+model.gamma*accumulator
        realized[i]=accumulator
    return {"activations":activations,"neutralize_market_inputs_to_training_mean":sensitivity,
            "critic_replay_rmse":float(np.sqrt(np.mean((values-realized)**2))),
            "critic_replay_correlation":float(np.corrcoef(values,realized)[0,1]),
            "raw_intensity_clip_fraction":float(np.mean(means[:,-1]<=-1)),
            "raw_intensity_p10_p50_p90":np.quantile(means[:,-1],[.1,.5,.9]).tolist()}


def main(output=OUTPUT):
    torch.set_num_threads(1)
    seal=json.loads((DEFAULT/"freeze.json").read_text())
    checkpoint=DEFAULT/"frozen"/(seal["selection"]["models"][0]+".zip")
    assert seal["checkpoint_digests"][checkpoint.name]==digest(checkpoint)
    policy=MeasuredPPO.load(checkpoint,device="cpu").policy
    result={"policy":checkpoint.name,"checkpoint_sha256":digest(checkpoint),"counts":parameter_counts(policy),
            "actor":str(policy.mlp_extractor.policy_net),"critic":str(policy.mlp_extractor.value_net),
            "feature_extractor":type(policy.features_extractor).__name__,"shares_identity_extractor":policy.share_features_extractor,
            "optimizer":type(policy.optimizer).__name__,
            "optimizer_defaults":{k:v for k,v in policy.optimizer.defaults.items() if isinstance(v,(float,int,str,list,tuple))},
            "initial_log_std":policy.log_std_init,"frozen_std":policy.log_std.detach().exp().tolist(),
            "ortho_init":policy.ortho_init,"distribution":type(policy.action_dist).__name__,
            "observations":["40 training-standardized market signals","10 original portfolio-state values"],
            "dev_probes":[],"stages":[]}
    folds=dev_folds()
    for name in ("2015-16","2017-18","2019-21"):
        source=V4/"runs/Control"/f"seed42-{name}"
        for budget in (25600,100352,250880):
            p=MeasuredPPO.load(source/f"{budget}.zip",device="cpu")
            training=json.loads((source/f"{budget}.json").read_text())
            state=training["last_rollout"]
            result["stages"].append({"fold":name,"budget":budget,
                    **{key:state[key] for key in ("policy_gradient_loss","value_loss","explained_variance",
                                                 "gradient_norm_mean","entropy_loss","std")},
                    "actual_unique_training_sessions":training["unique_training_sessions"]})
            if budget==250880:
                with gzip.open(source/f"{budget}-cost1.json.gz","rt") as stream:
                    path=json.load(stream)["replay"]
                result["dev_probes"].append({"fold":name,**probe(folds[name],p,path)})
    write(output/"architecture-audit.json",result)
    print(result["counts"],flush=True)

def l2_audit(output=OUTPUT):
    plan=json.loads((output/"regularization-plan.json").read_text())
    checks=[]
    for item in plan.values():
        name=item["parent"]
        strength=item["config"]["decay"]
        folder=(V4 if name=="Control" else output)/"runs"/name/"seed42-2015-16"
        kind=MeasuredRecurrent if name.startswith("LSTM") else MeasuredPPO
        model=kind.load(folder/"25600.zip",device="cpu")
        norm=sqrt(sum(float(value.detach().square().sum()) for value in model.policy.parameters()))
        gradient=json.loads((folder/"25600.json").read_text())["last_rollout"]["gradient_norm_mean"]
        checks.append({"parent":name,"training_fold":"2015-16","budget":25600,"weight_norm":norm,
                       "actual_preclip_mean_gradient":gradient,"l2_strength":strength,
                       "l2_gradient_norm":strength*norm,
                       "l2_to_clipped_gradient":strength*norm/max(min(gradient,.5),1e-10)})
    write(output/"l2-scale-audit.json",checks)



if __name__=="__main__":
    main()
    if (OUTPUT/"regularization-plan.json").exists():
        l2_audit()

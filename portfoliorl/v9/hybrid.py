"""Frozen V1 portfolio environment with asset-ordered predictive inputs."""
from dataclasses import dataclass
from functools import lru_cache
import json

from gymnasium import spaces
import numpy as np

from cryptorl.etf.data import digest
from portfoliorl.v2.features import ObservationEnv
from portfoliorl.v2.protocol import EPISODE,REWARD
from portfoliorl.v2.run import build
from portfoliorl.v9.prediction import TARGETS

@dataclass(frozen=True)
class Profile:
    components: tuple
    family: str = "TQC"


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=12)
def cache(output,fold):
    manifest = read(output/"prediction-manifest.json")
    path = output/f"{fold}-predictions.npz"
    record = manifest["folds"][fold]
    if digest(path)!=record["sha256"]:
        raise ValueError("Prediction cache checksum differs")
    for fits in record["fits"].values():
        for fit in fits:
            if not fit["latest_training_feature"]<=fit["latest_label_maturity"]<fit["fit_date"]<=fit["prediction_first"]:
                raise ValueError("Predictive chronology contract failed")
    with np.load(path,allow_pickle=False) as values:
        return {name:values[name] for name in values.files}


def transform(values,target,representation):
    kind,_ = TARGETS[target]
    if kind in ("risk","downside"):
        x = np.log(np.maximum(values,.005)/.15)
    elif kind=="binary":
        x = (values-.5)*4
    else:
        x = values/.05
    if representation=="absolute":
        return x
    if representation=="centered":
        return x-x.mean(axis=1,keepdims=True)
    if representation=="market":
        return x.mean(axis=1,keepdims=True)
    if representation=="rank":
        return ((x[:,:,None]>x[:,None,:]).sum(axis=2)+
                .5*(x[:,:,None]==x[:,None,:]).sum(axis=2)-2)/1.5
    raise ValueError("Unknown predictive representation")


def matrix(store,profile,mode="live"):
    arrays = []
    for target,representation in profile.components:
        key = f"baseline__{target}" if mode=="baseline" else target
        data = transform(store[key],target,representation)
        arrays.append(data)
    values = np.column_stack(arrays).clip(-8,8).astype(np.float32)
    if mode=="neutral":
        values[:] = 0.
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite predictive observations")
    return values


class HybridEnv(ObservationEnv):
    def __init__(self,frame,features,norm,forecasts,**kwargs):
        super().__init__(frame,features,norm,groups=(),**kwargs)
        self.forecasts = forecasts
        width = 50+forecasts.shape[1]
        if self.observation_space.shape!=(50,) or len(frame)!=len(forecasts):
            raise ValueError("Original observation or predictive alignment changed")
        self.observation_space = spaces.Box(-np.inf,np.inf,(width,),np.float32)

    def observation(self):
        return np.concatenate((super().observation(),self.forecasts[self.i]))


def make(fold,prepared,forecasts,training=False,cost=1,in_sample=False):
    features,norm,_ = prepared
    if training or in_sample:
        n = len(fold.train)
        return HybridEnv(fold.train,features.loc[fold.train.index],norm,forecasts[:n],
                         episode=EPISODE if training else None,reward=REWARD,cost=cost)
    return HybridEnv(fold.history,features,norm,forecasts,start=fold.evaluation[0],cost=cost,reward=REWARD)


def grid(selection):
    choices = {}
    for targets,prefix in ((("return5","return20","return60"),"Return"),
                           (("risk5","risk20","downside20"),"Risk"),
                           (("relative20","relative60","leader20"),"Relative"),
                           (("direction5","direction20","loss20"),"Probability")):
        accepted = [target for target in targets if target in selection]
        for target in accepted:
            choices[f"{prefix}-{target}"] = Profile(((target,"absolute"),))
        if len(accepted)>1:
            choices[f"{prefix}-Joint"] = Profile(tuple((target,"absolute") for target in accepted[:2]))
    risks = [target for target in ("risk20","risk5","downside20") if target in selection]
    rels = [target for target in ("relative20","relative60","leader20") if target in selection]
    if risks:
        preferred = risks[0]
        choices["Risk-Centered"] = Profile(((preferred,"centered"),))
        choices["Risk-Market"] = Profile(((preferred,"market"),))
        choices["Risk-Rank"] = Profile(((preferred,"rank"),))
        if len(risks)>1:
            choices["Risk-LevelSpread"] = Profile(((preferred,"market"),(risks[1],"centered")))
    if rels:
        choices["Relative-Rank"] = Profile(((rels[0],"rank"),))
        if risks:
            choices["Risk-Relative"] = Profile(((risks[0],"absolute"),(rels[0],"rank")))
    if risks and "return20" in selection:
        choices["Return-Risk"] = Profile((("return20","absolute"),(risks[0],"absolute")))
    if "loss20" in selection:
        choices["Downside-Centered"] = Profile((("loss20","centered"),))
        choices["Downside-Market"] = Profile((("loss20","market"),))
        choices["Downside-Rank"] = Profile((("loss20","rank"),))
        choices["Downside-LevelRank"] = Profile((("loss20","market"),("loss20","rank")))
    preferred_importance = ("Risk-risk5","Risk-risk20","Risk-downside20","Risk-Joint","Risk-Market",
                            "Risk-Centered","Risk-Rank","Risk-LevelSpread","Relative-Rank","Risk-Relative",
                            "Return-Risk","Return-return5","Return-return20","Relative-relative20")
    order = list(dict.fromkeys((*preferred_importance,*choices)))
    return {name:choices[name] for name in order if name in choices and choices[name].components not in
            {choices[k].components for k in order[:order.index(name)] if k in choices}}

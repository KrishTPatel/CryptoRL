"""Compact architectures on the unchanged 50 V1 observations."""

from dataclasses import dataclass
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


@dataclass(frozen=True)
class Architecture:
    hidden: tuple[int,...] = (64,64)
    kind: str = "mlp"
    embedding: int = 0
    lstm: int = 0
    decay: float = 0.

    def kwargs(self):
        result={"net_arch":{"pi":list(self.hidden),"vf":list(self.hidden)}}
        if self.kind!="mlp":
            result.update(features_extractor_class=AssetEncoder,
                          features_extractor_kwargs={"width":self.embedding,"kind":self.kind})
        if self.lstm:
            result.update(lstm_hidden_size=self.lstm,n_lstm_layers=1,
                          shared_lstm=False,enable_critic_lstm=True)
        if self.decay:
            result["optimizer_kwargs"]={"eps":1e-5,"weight_decay":self.decay}
        return result


class AssetEncoder(BaseFeaturesExtractor):
    """Four fixed-order ETF slots and an unchanged ten-value portfolio suffix."""

    def __init__(self,observation_space,width,kind):
        if observation_space.shape!=(50,):
            raise ValueError("Structured model requires the V1 four-ETF schema")
        super().__init__(observation_space,4*width+10+(width if kind=="pooled" else 0))
        self.width,self.kind=width,kind
        self.shared=nn.Sequential(nn.Linear(10,width),nn.Tanh()) if kind!="independent" else None
        self.independent=nn.ModuleList(nn.Sequential(nn.Linear(10,width),nn.Tanh()) for _ in range(4)) if kind=="independent" else None
        if kind=="attention":
            # Slot identity prevents attention from treating named assets as interchangeable.
            self.identity=nn.Parameter(torch.zeros(4,width))
            self.attention=nn.MultiheadAttention(width,2,dropout=0.,batch_first=True)
            self.norm=nn.LayerNorm(width)

    def forward(self,obs):
        markets=obs[...,:40].reshape(-1,4,10)
        x=self.shared(markets) if self.shared is not None else torch.stack(
            [layer(markets[:,index]) for index,layer in enumerate(self.independent)],dim=1)
        if self.kind=="attention":
            labelled=x+self.identity
            message,_=self.attention(labelled,labelled,labelled,need_weights=False)
            x=self.norm(x+message)
        fields=[x.flatten(1),obs[...,40:]]
        if self.kind=="pooled":
            fields.append(x.mean(dim=1))
        return torch.cat(fields,dim=-1)


GRID={
    "Control":Architecture(),
    "MLP16":Architecture((16,)), "MLP32":Architecture((32,)),
    "MLP16x2":Architecture((16,16)), "MLP32x2":Architecture((32,32)),
    "MLP128x2":Architecture((128,128)), "MLP48x3":Architecture((48,48,48)),
    "Shared8":Architecture((32,32),"shared",8),
    "Shared16":Architecture((32,32),"shared",16),
    "Shared32":Architecture((32,32),"shared",32),
    "Independent16":Architecture((32,32),"independent",16),
    "Pooled16":Architecture((32,32),"pooled",16),
    "Attention16":Architecture((32,32),"attention",16),
    "LSTM16":Architecture((32,32),lstm=16),
    "LSTM32":Architecture((32,32),lstm=32),
    "LSTM64":Architecture((32,32),lstm=64),
}

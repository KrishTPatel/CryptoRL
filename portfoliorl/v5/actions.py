"""Feasible ETF actions with the likelihood defined on the latent PPO draw."""

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Normal
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy

from cryptorl.etf.env import project
from portfoliorl.v2.features import ObservationEnv


NAMES = ("Increment","Gate","Transfer","Stick")
WIDTH = {"Increment":6,"Gate":7,"Transfer":11,"Stick":5}


def stick_weights(signals):
    weights = []
    left = 1.
    for i,signal in enumerate(signals):
        neutral = 1/(len(signals)+1-i)
        ratio = neutral + (1-neutral if signal>=0 else neutral)*signal
        removed = ratio*left
        weights.append(removed)
        left -= removed
    return np.array([*weights,left])


def policy_target(name, weights, action):
    raw = np.asarray(action,dtype=float).clip(-1,1)
    if name=="Increment":
        return project(weights+raw[:-1]),max(0.,raw[-1])
    if name=="Gate":
        return project(raw[:5]),float(raw[6]>=.5)*(raw[5]+1)/2
    if name=="Transfer":
        donor,recipient = project(raw[:5]),project(raw[5:10])
        available=np.minimum(weights,donor)
        return weights-available+available.sum()*recipient,max(0.,raw[-1])
    if name=="Stick":
        return stick_weights(raw[:-1]),max(0.,raw[-1])
    raise ValueError("Unknown action configuration")


class ActionEnv(ObservationEnv):
    def __init__(self, frame, features, norm, *, name, **kwargs):
        super().__init__(frame,features,norm,groups=(),**kwargs)
        self.name = name
        if name!="Control":
            low=np.full(WIDTH[name],-1,dtype=np.float32)
            if name=="Gate":
                low[-1]=0
            self.action_space=gym.spaces.Box(low,np.ones_like(low),dtype=np.float32)

    def step(self, action):
        if self.name=="Control":
            return super().step(action)
        value=np.asarray(action,dtype=float)
        if value.shape!=self.action_space.shape or not np.isfinite(value).all() or self.i>=self.last:
            raise ValueError("Invalid action or completed episode")
        clipped = np.clip(value,self.action_space.low,self.action_space.high)
        marked = np.r_[self.shares*self.closes[self.i],self.cash]/self.equity
        target,intensity=policy_target(self.name,marked,clipped)
        return self.rebalance(target,float(intensity),clipped.tolist())


class HybridGate(DiagGaussianDistribution):
    """Six independent Gaussian draws and one explicit Bernoulli gate."""

    def __init__(self):
        super().__init__(6)

    def proba_distribution_net(self, latent_dim, log_std_init=0.0):
        return nn.Linear(latent_dim,7),nn.Parameter(torch.ones(6)*log_std_init)

    def proba_distribution(self, mean_actions, log_std):
        self.distribution=Normal(mean_actions[...,:6],torch.ones_like(mean_actions[...,:6])*log_std.exp())
        self.gate=Bernoulli(logits=mean_actions[...,6:])
        return self

    def log_prob(self, actions):
        return self.distribution.log_prob(actions[...,:6]).sum(dim=-1)+self.gate.log_prob(actions[...,6:]).sum(dim=-1)

    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)+self.gate.entropy().sum(dim=-1)

    def sample(self):
        return torch.cat((self.distribution.rsample(),self.gate.sample()),dim=-1)

    def mode(self):
        return torch.cat((self.distribution.mean,(self.gate.probs>.5).to(self.distribution.mean.dtype)),dim=-1)


class GatePolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        # SB3 PPO continues to store and evaluate the exact untransformed draw.
        self.action_dist=HybridGate()
        super()._build(lr_schedule)

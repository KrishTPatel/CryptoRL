"""Stateful deterministic inference for one ordered episode or vector batch."""

import numpy as np


class RecurrentInference:
    def __init__(self, policy, *, reset_every=None):
        if reset_every is not None and (type(reset_every) is not int or reset_every < 1):
            raise ValueError("reset_every must be a positive decision count")
        self.policy = policy
        self.reset_every = reset_every
        self.state = None

    def predict(self, observation, episode_start):
        starts = np.asarray(episode_start, dtype=bool)
        action, self.state = self.policy.predict(
            observation, state=self.state, episode_start=starts, deterministic=True
        )
        if not all(np.isfinite(item).all() for item in self.state):
            raise FloatingPointError("Non-finite recurrent inference state")
        return action

    def choose(self, observation, step):
        restart = step == 0 or (self.reset_every is not None and step % self.reset_every == 0)
        if step == 0:
            self.state = None
        return self.predict(observation, [restart])


def sequence(policy, observations):
    runner = RecurrentInference(policy)
    actions, states = [], []
    for step, obs in enumerate(observations):
        actions.append(int(runner.choose(obs, step)))
        states.append(tuple(item.copy() for item in runner.state))
    return actions, states

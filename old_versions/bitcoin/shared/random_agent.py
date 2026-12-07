"""Seeded random baseline for a discrete Gymnasium trading environment."""

import numpy as np


def run_random_episode(env, *, seed=None, options=None):
    """Run one episode using uniform actions from the environment's action space."""
    rng = np.random.default_rng(seed)
    _, initial = env.reset(seed=seed, options=options)
    steps = []
    terminated = truncated = False
    while not (terminated or truncated):
        action = int(rng.integers(env.action_space.start, env.action_space.start + env.action_space.n))
        _, reward, terminated, truncated, info = env.step(action)
        steps.append({**info, "action": action, "reward": reward})
    return initial, steps

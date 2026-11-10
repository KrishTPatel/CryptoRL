from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from trading_env import CryptoTradingEnv


ACTIONS = (0, 1, 2)


def _state_to_index(state: np.ndarray, bins: Tuple[int, int, int, int] = (12, 12, 12, 12)) -> Tuple[int, int, int, int]:
    """Convert a continuous observation into discrete bins for tabular Q-learning."""
    bounds = (
        (-0.25, 0.25),
        (0.0, 1.0),
        (0.0, 1.0),
        (0.0, 1.0),
    )
    idx = []
    for value, (low, high), count in zip(state, bounds, bins):
        clipped = np.clip(float(value), low, high)
        width = high - low
        if width == 0:
            idx.append(0)
            continue
        bin_id = int((clipped - low) / width * (count - 1))
        idx.append(max(0, min(count - 1, bin_id)))
    return tuple(idx)


def train_q_learning(
    env: CryptoTradingEnv,
    episodes: int = 300,
    max_steps: int | None = None,
    learning_rate: float = 0.1,
    discount: float = 0.95,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.995,
    seed: int = 42,
    bins: Tuple[int, int, int, int] = (12, 12, 12, 12),
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    state_shape = (bins[0], bins[1], bins[2], bins[3], len(ACTIONS))
    q_table = np.zeros(state_shape, dtype=np.float64)

    epsilon = float(epsilon_start)
    rewards: List[float] = []
    final_value = 0.0

    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        state_key = _state_to_index(obs, bins)
        episode_reward = 0.0
        terminated = False
        steps = 0

        while not terminated and (max_steps is None or steps < max_steps):
            if rng.random() < epsilon:
                action = int(rng.integers(0, len(ACTIONS)))
            else:
                action = int(np.argmax(q_table[state_key + (slice(None),)]))

            next_obs, reward, terminated, truncated, info = env.step(action)
            next_key = _state_to_index(next_obs, bins)
            best_next = float(np.max(q_table[next_key + (slice(None),)]))
            old_value = q_table[state_key + (action,)]
            new_value = old_value + learning_rate * (reward + discount * best_next - old_value)
            q_table[state_key + (action,)] = new_value

            state_key = next_key
            episode_reward += float(reward)
            steps += 1

        rewards.append(episode_reward)
        final_value = float(info.get('portfolio_value', final_value))
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    return {
        'episode_rewards': rewards,
        'final_value': final_value,
        'epsilon': epsilon,
        'q_table': q_table,
        'actions': ACTIONS,
    }


def evaluate_policy(
    env: CryptoTradingEnv,
    q_table: np.ndarray,
    bins: Tuple[int, int, int, int] = (12, 12, 12, 12),
    seed: int = 42,
) -> Dict[str, Any]:
    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    value = float(info['portfolio_value'])
    terminated = False

    while not terminated:
        state_key = _state_to_index(obs, bins)
        action = int(np.argmax(q_table[state_key + (slice(None),)]))
        obs, reward, terminated, _, info = env.step(action)
        total_reward += float(reward)
        value = float(info['portfolio_value'])

    return {
        'total_reward': total_reward,
        'final_value': value,
    }


def main() -> None:
    base = Path(__file__).resolve().parent
    df = pd.read_csv(base / 'data' / 'btc_usd.csv')
    env = CryptoTradingEnv(df)
    metrics = train_q_learning(env, episodes=250, max_steps=len(df) - 1, seed=7)
    eval_metrics = evaluate_policy(env, metrics['q_table'])
    print(f'Average episode reward: {np.mean(metrics["episode_rewards"]):,.2f}')
    print(f'Final portfolio value after training: ${metrics["final_value"]:,.2f}')
    print(f'Policy evaluation final value: ${eval_metrics["final_value"]:,.2f}')
    print(f'Policy evaluation total reward: {eval_metrics["total_reward"]:,.2f}')


if __name__ == '__main__':
    main()

import numpy as np

from q_learning_agent import train_q_learning
from trading_env import CryptoTradingEnv


def test_train_q_learning_runs_and_returns_metrics():
    df = np.genfromtxt('data/btc_usd.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
    env = CryptoTradingEnv({
        'close': df['close'].astype(float)
    })

    metrics = train_q_learning(
        env=env,
        episodes=5,
        max_steps=20,
        learning_rate=0.1,
        discount=0.9,
        epsilon_start=1.0,
        epsilon_end=0.1,
        epsilon_decay=0.9,
    )

    assert 'episode_rewards' in metrics
    assert 'final_value' in metrics
    assert len(metrics['episode_rewards']) == 5
    assert metrics['final_value'] >= 0

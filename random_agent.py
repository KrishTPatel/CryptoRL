from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from trading_env import CryptoTradingEnv

BASE = Path(__file__).parent
df = pd.read_csv(BASE / 'data' / 'btc_usd.csv')
env = CryptoTradingEnv(df)
rng = np.random.default_rng(42)
obs, info = env.reset(seed=42)
values = [info['portfolio_value']]
actions = {0: 0, 1: 0, 2: 0}

while True:
    action = int(rng.integers(0, 3))
    obs, reward, terminated, truncated, info = env.step(action)
    actions[action] += 1
    values.append(info['portfolio_value'])
    if terminated or truncated:
        break

buy_hold = 10_000 * df['close'].to_numpy() / df['close'].iloc[0]
print(f'Random agent final portfolio: ${values[-1]:,.2f} ({(values[-1] / 10_000 - 1)*100:+.2f}%)')
print(f'Buy-and-hold final portfolio: ${buy_hold[-1]:,.2f} ({(buy_hold[-1] / 10_000 - 1)*100:+.2f}%)')
print(f'Actions: buy={actions[0]}, hold={actions[1]}, sell={actions[2]}')
print(f'Final cash: ${info["cash"]:,.2f}; BTC: {info["btc"]:.8f}')

plt.figure(figsize=(11, 5))
plt.plot(df['timestamp'], values, label='Random agent')
plt.plot(df['timestamp'], buy_hold, label='BTC buy-and-hold')
plt.axhline(10_000, linestyle='--', alpha=0.5, label='Starting capital')
plt.xlabel('Time (UTC)')
plt.ylabel('Portfolio value (USD)')
plt.title('Random BTC Trading Baseline')
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()
out = BASE / 'baseline.png'
plt.savefig(out, dpi=150)
print(f'Chart saved to {out}')

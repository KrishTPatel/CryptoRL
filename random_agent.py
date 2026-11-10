from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from trading_env import CryptoTradingEnv

BASE = Path(__file__).resolve().parent

# Load historical Bitcoin prices
df = pd.read_csv(BASE / "data" / "btc_usd.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

# Initialize environment with $10,000
env = CryptoTradingEnv(df)
rng = np.random.default_rng(42)

obs, info = env.reset(seed=42)

values = [info["portfolio_value"]]
actions = {0: 0, 1: 0, 2: 0}

buy_indices = []
sell_indices = []

# Run random trading simulation
while True:
    execution_index = env.i

    # 0 = Buy, 1 = Hold, 2 = Sell
    action = int(rng.integers(0, 3))
    btc_before = env.btc

    obs, reward, terminated, truncated, info = env.step(action)

    actions[action] += 1
    values.append(info["portfolio_value"])

    # Record executed trades
    if action == 0 and env.btc > btc_before:
        buy_indices.append(execution_index)

    elif action == 2 and env.btc < btc_before:
        sell_indices.append(execution_index)

    if terminated or truncated:
        break

# Calculate performance
prices = df["close"].to_numpy(dtype=float)
times = df["timestamp"]

buy_hold = 10_000 * prices / prices[0]

print(
    f"Random agent final portfolio: ${values[-1]:,.2f} "
    f"({(values[-1] / 10_000 - 1)*100:+.2f}%)"
)

print(
    f"Buy-and-hold final portfolio: ${buy_hold[-1]:,.2f} "
    f"({(buy_hold[-1] / 10_000 - 1)*100:+.2f}%)"
)

print(
    f"Actions: buy={actions[0]}, "
    f"hold={actions[1]}, sell={actions[2]}"
)

print(
    f"Executed trades: buys={len(buy_indices)}, "
    f"sells={len(sell_indices)}"
)

print(f'Final cash: ${info["cash"]:,.2f}')
print(f'Final BTC: {info["btc"]:.8f}')

# Create charts
fig, (ax_price, ax_portfolio) = plt.subplots(
    2, 1,
    figsize=(13, 8),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 2]}
)

# Chart 1: BTC price with buy/sell markers
ax_price.plot(
    times, prices,
    color="steelblue",
    linewidth=1.5,
    label="BTC/USD Price"
)

ax_price.scatter(
    times.iloc[buy_indices],
    prices[buy_indices],
    marker="^",
    s=48,
    color="green",
    label="Buy",
    zorder=3
)

ax_price.scatter(
    times.iloc[sell_indices],
    prices[sell_indices],
    marker="v",
    s=48,
    color="red",
    label="Sell",
    zorder=3
)

ax_price.set_ylabel("BTC Price (USD)")
ax_price.set_title("Random BTC Trading - Buy/Sell Markers")
ax_price.legend()
ax_price.grid(alpha=0.2)

# Chart 2: Portfolio performance
ax_portfolio.plot(
    times, values,
    label="Random Agent Portfolio"
)

ax_portfolio.plot(
    times, buy_hold,
    label="BTC Buy-and-Hold"
)

ax_portfolio.axhline(
    10_000,
    linestyle="--",
    color="gray",
    alpha=0.5,
    label="Starting Capital"
)

ax_portfolio.set_xlabel("Time (UTC)")
ax_portfolio.set_ylabel("Portfolio Value (USD)")
ax_portfolio.legend()
ax_portfolio.grid(alpha=0.2)

# Save PNG
fig.autofmt_xdate()
fig.tight_layout()

out = BASE / "baseline.png"
fig.savefig(out, dpi=160)
plt.close(fig)

print(f"Chart saved to {out}")

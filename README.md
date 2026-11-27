# CryptoRL

`trading_env.py` defines a simulated BTC account that buys, holds, or sells
as it steps through closing prices supplied by the caller.

Install dependencies with `python -m pip install -r requirements.txt`.

```python
import numpy as np
from trading_env import CryptoTradingEnv

env = CryptoTradingEnv(np.array([100.0, 101.0]))
env.reset()
observation, reward, terminated, truncated, info = env.step(0)
```

## Live Bitcoin price

Run `python trading_env.py` to open a desktop BTC/USD chart. It uses Kraken's
public trade stream and needs an internet connection and an interactive
Matplotlib backend. It refreshes the view every 250 ms using the latest
available trades. Close the window to stop the feed.

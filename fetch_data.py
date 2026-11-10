from pathlib import Path
import ccxt
import pandas as pd

OUT = Path(__file__).parent / 'data' / 'btc_usd.csv'
OUT.parent.mkdir(exist_ok=True)
exchange = ccxt.kraken({'enableRateLimit': True})
# Kraken uses XBT internally; CCXT normalizes the symbol to BTC/USD.
rows = exchange.fetch_ohlcv('BTC/USD', timeframe='1h', limit=720)
if len(rows) < 2:
    raise RuntimeError('Not enough price candles returned')
df = pd.DataFrame(rows, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
df = df.iloc[:-1].copy()  # Exclude the currently forming candle.
df.to_csv(OUT, index=False)
print(f'Saved {len(df)} completed hourly BTC/USD candles to {OUT}')

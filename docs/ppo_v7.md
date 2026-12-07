# PPO V7 · Adaptive trading frequency and learned patience

[Phase 12B report](ppo_v7_phase12b.md) covers the expanded Coinbase dataset, staged calibration, and development replays.

## Feasibility and data isolation

The pilot uses Coinbase Exchange spot BTC/USD five-minute OHLCV from
2025-01-01 00:00 UTC through 2025-03-31 23:55 UTC inclusive. The bounded
public candle API supplied 25,920 unique bars, zero missing intervals and zero
duplicate timestamps after pagination. The longest contiguous segment covers
the full 90 days. The CSV is 1,916,620 bytes. The complete pilot, including
seven checkpoints and compressed decision histories, occupies about 16 MiB.
At the observed density, one year is approximately 7.8 MB of CSV.

Kraken publishes authentic five-minute OHLCVT in its historical archives.
Its current complete download extends into the reserved window, and the
current-quarter downloads overlap it. Older quarterly asset URLs tested
through 2025 Q4 returned HTTP 403, so this stage did not acquire those
archives. Kraken's recent OHLC API only offers roughly 60 hours of five-minute
candles. The importer accepts a vetted, already date-bounded Kraken
`XBTUSD_5.csv` as an alternative. A multi-year Kraken-only sample and its
quality remain unverified. [Kraken OHLCVT archive](https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data)

Coinbase pages the API at up to 300 bars per request and warns that no-trade
buckets may be missing. V7 filters the requested pages, checks completeness
and conflicting duplicates, and leaves gaps unfilled. The venue is recorded
on the artifact. Coinbase and Kraken bars have a common OHLCV format, while
price, volume and spreads are venue-specific. Any future live inference should
validate the chosen venue and completed-candle semantics before deployment.
V7 does not connect to the live engine. [Coinbase Exchange candle documentation](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles)

The data boundary is the registered reserved start, 2026-02-23 23:00 UTC.
The code checks request windows before I/O. It rejects incoming rows at or
after the boundary and checks the V7-only local cache digest. A candle can
only be used if its close is at or before the end of the permitted interval.

| Fold | Training UTC, exclusive end | Validation UTC, exclusive end | Train / validation bars |
| --- | --- | --- | --- |
| 1 | Jan 1 → Feb 6 | Feb 6 → Feb 24 | 10,368 / 5,184 |
| 2 | Jan 1 → Feb 24 | Feb 24 → Mar 14 | 15,552 / 5,184 |
| 3 | Jan 1 → Mar 14 | Mar 14 → Apr 1 | 20,736 / 5,184 |

Every fold has its own training-only statistics and independent validation
warm-up. Training and validation never share candles within a fold. The
pilot trains and evaluates only fold 1. All three folds passed preparation.

## Policy and reward

One MLP PPO policy receives a flat 269-element float32 observation. It
contains 24 rows ordered oldest first, with these 11 columns per row:
five-minute close return, relative SMA20, relative EMA20, RSI14 (0–1),
relative MACD12/26, relative MACD signal9, relative MACD histogram,
relative Bollinger upper and lower bands (20 bars, two standard deviations),
24-bar return volatility, and relative volume versus the preceding 24 bars.
The five final values are cash allocation, BTC allocation, cumulative return,
drawdown fraction and previous action code. Each market column is z-scored
using only its training fold. The processor needs 197 contiguous input bars.
All indicators are causal and reset after gaps. The window spans two hours.

The initial observation omits trade recency, count, turnover, costs, recent
portfolio returns and hourly market context. Recency and execution outcomes
are logged for replay. A separate observation ablation can add one grouped
set of trailing portfolio diagnostics or completed-hour context while keeping
reward, budget and seeds fixed. Completed hourly context should only admit an
hour after all twelve constituent candles finish.

Hold, Buy 25% of available cash, or Sell 25% of held BTC are eligible every
five minutes, including consecutively. Fees come out of the buy budget or
sale proceeds. The action uses the completed close and the simulator fills
at the following bar's observed open with adverse slippage. The next close
marks equity. There is no forced exit, leverage, cooldown or synthetic hold
bonus. Episodes start only in contiguous valid intervals and end by time limit.

The reward records base `100 × ln(next_equity / previous_equity)` and
subtracts each shaped component independently. The turnover denominator is
cash plus BTC marked at the fill reference open before execution. A frequency
penalty requires a fill. Drawdown increases and negative base returns are
penalized by their respective coefficients. Shaping never changes equity.

## Pilot calibration and results

Five three-day random-policy rollouts on **training only** supplied 4,320
observations and 2,860 fills. Median nonzero absolute base reward was 0.03431
(p10 0.00542, p90 0.11476). Median filled turnover was 0.12376 and median
positive drawdown increase was 0.0003367. The center coefficients target
15% of a typical base move per relevant component. For center coefficients,
the typical turnover, frequency and drawdown penalties each contribute
about 0.00515 reward units when applied.

| Component | Proposed center | Proposed calibration range |
| --- | ---: | ---: |
| Turnover | 0.041585 | 0.013862 to 0.083169 |
| Frequency | 0.005147 | 0.001716 to 0.010293 |
| Drawdown | 15.2853 | 5.0951 to 30.5706 |
| Asymmetric loss | 0.15 | 0.05 to 0.30 |

All seven smoke variants trained for 1,024 transitions (85.33 simulated
market hours each) with seed 42. They were evaluated on the same 72-hour
episode starting February 7 at 00:00 UTC, with zero, standard and double
costs. Standard costs are 0.10% fees and 0.05% slippage per fill.

| Variant | Standard-cost return | Holds | Executed trades/day |
| --- | ---: | ---: | ---: |
| Control | −2.70% | 51.7% | 138.3 |
| T | −2.69% | 59.6% | 115.3 |
| F | −2.69% | 59.4% | 116.0 |
| TF | −2.41% | 64.7% | 101.3 |
| TFD | −1.97% | 65.4% | 99.3 |
| TFL | −1.97% | 65.4% | 99.3 |
| Full | −1.63% | 67.0% | 94.7 |

Frozen V4 seed 42 returned −0.33%, cash 0%, and buy-and-hold −0.25% on
this slice. V4 decisions ran only at 00:00 and 12:00 UTC on completed
hourly aggregates from the same Coinbase tape, with execution and equity
marks aligned to V7. This is a retrospective cross-venue diagnostic.
The dates overlap frozen V4's Kraken training period. No comparative
profitability or learned patience claim follows from one seed and episode.

The run records the quantiles of rewards, individual penalties and rollout
advantages, plus PPO value loss and entropy. For example, Control advantage
p10/median/p90 was −1.71/0.98/2.52, compared with Full −2.76/2.62/5.72.
PPO entropy was approximately 1.07–1.08 nats and value loss ranged
from 0.98 to 9.38. Seven variants took 0.26–0.30 seconds of PPO learning
each on the current CPU. At the original V4 budget of 101,376 hours,
V7 would need 1,216,512 transitions per run. A linear extrapolation is
roughly 5.5–6.3 serial CPU hours for 63 runs before preparation, evaluation,
export and longer-run effects. This is a feasibility estimate.

The pilot flags constant actions, exposure at or below 1% or at or above 99%
throughout an episode, and at least 144 fills per day. It measures opposite
fills within 15 minutes as rapid reversals. These flags are diagnostics.
Even the lowest observed rate of 94.7 fills per day incurred substantial
costs. Regime summaries use the trailing 24-hour close return.

## Proposed controlled experiment

Freeze the centers above, the 269-input schema and standard PPO settings
before starting. Use seeds 42, 123, 456 and three expanding folds. Use
gamma `0.999^(1/12)` and lambda `0.95^(1/12)`; these preserve the existing
hourly discount and trace decay. Keep entropy at 0.010 in the reward
comparison. Investigate fixed entropy coefficients and entropy decay in a
separate experiment with the reward and all other settings held constant.
Match market-hour budgets between newly trained five-minute and twelve-hour
comparators. Match actual evaluation timestamps for all replay comparisons.

Rank variants by mean standard-cost net episode return, weighting folds and
seeds equally. Compare each variant against its paired V7-Control,
frozen V4, cash, buy and hold, fixed 25/50/75%, SMA, RSI, random five-minute,
frequency-matched random and exposure-matched allocation. Use zero-cost and
double-cost outcomes as sensitivity checks. Require positive mean and positive
returns in at least two seed averages, improvement over cash and
exposure-matched allocation, median turnover below Control, and no
degeneracy flags before advancing a candidate. Break ties by lower worst-fold
drawdown and then lower turnover. Report every result, even if none advances.
The exposure and frequency matched benchmarks are retrospective diagnostics.
A full batch still requires approval, a confirmed historical venue, and a
larger coverage check.

## Reproduce and inspect

```bash
source .venv/bin/activate
python -m pip install -r requirements/requirements-terminal.txt
python -m cryptorl.v7 --directory runs/v7/reproduction fetch --start 2025-01-01 --end 2025-04-01
python -m cryptorl.v7 --directory runs/v7/reproduction pilot --steps 1024 --episode-steps 864
python -m unittest discover -s tests -q
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

The existing artifacts are under `runs/v7`, including `dataset.json`,
`pilot/design.json`, `pilot/folds.json`, `pilot/normalizer.json` and
`pilot/results.json`. The V7 Research page reads the default path and includes
five-minute playback, actual decisions, policy probabilities, executed markers,
costs, drawdown, Hold streaks and V4/benchmark equity overlays. Use a new
directory for CLI reproductions to preserve the existing artifacts. The pilot command remains capped. Phase 12B uses the separate screen command with an initial 25,000-decision budget.

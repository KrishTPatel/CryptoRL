# PPO V7 Phase 12B

## Design

The Coinbase research window is 2023-01-01 inclusive through 2026-01-01 exclusive in UTC. The last 60 days are set aside for V7 confirmation. All three folds fit their own normalizers on their expanding training windows. Three disjoint 72-hour slices per fold are selected at fixed quantiles of eligible validation starts. Each slice starts on a 12-hour boundary and uses common timestamps for every policy and cost scenario. The frozen reserved boundary is 2026-02-23 23:00 UTC. The confirmation slice is excluded from model fitting, reward selection, and replay.

Coinbase provides native BTC/USD spot candles, with up to 300 observations per request. The downloader uses bounded daily pages, SHA-256 checkpoints, pacing, server-directed retry delays, and exponential backoff. The 90-day pilot cache can supply its existing pages. Identical candles are counted and deduplicated, conflicting candles fail validation, and gaps remain gaps. The published manifest pins the complete CSV digest. Coinbase data differs from Kraken spot data used by the frozen V4 refit and the live feed. [Coinbase Exchange candle API](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles)

Kraken's currently published complete download extends through September 2026. Its listed quarterly increments also intersect or follow the frozen reserved boundary. Coinbase supplies a single exchange across the research window. [Kraken OHLCVT archive](https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data)

### Screening and promotion

1. Train Control and four nonzero levels each of turnover and frequency, at 0.5×, 1×, 2×, and 4× the provisional centers. Disable both downside terms.
2. Pair the top two isolated turnover levels with the top two isolated frequency levels. Rank on mean standard-cost net return, then worst-episode drawdown, then median turnover.
3. Select the highest-ranked execution-shaped policy and add drawdown, asymmetric loss, and both together. Compare each against the same execution-shaped baseline. Drawdown uses increases in marked portfolio drawdown. Asymmetric loss uses negative marked portfolio log return. Neither depends on realized P&L or action identity.
4. In a separate comparison, hold the baseline reward fixed and compare entropy at 0.010, entropy at 0.001, and linear decay from 0.010 to 0.001 over the initial decision budget. Exclude the entropy ablation from reward promotion.
5. Promote only candidates with positive mean standard-cost net return above cash and Control, positive mean excess return over matched exposure, positive results in a majority of episodes, folds, and seeds, worst drawdown no higher than Control, lower median turnover than Control, and zero flagged episodes.

Use standard PPO with 512-step rollouts, batch size 128, ten optimization epochs, learning rate 0.0003, gamma 0.995 and GAE lambda 0.99. The rollout spans 42.67 market hours. The discount e-folding horizon is 16.62 hours and the combined gamma-lambda e-folding horizon is 5.53 hours. The three-day episode spans those horizons, and rollout boundaries are longer than both. Entropy is fixed at 0.010 for reward comparisons. Record raw rollout advantage quantiles, training action counts, reward component distributions, policy and value loss, entropy, approximate KL, clip fraction, and explained variance.

Requested progress targets are 25,000, 100,000, 300,000, and 1,216,512 decisions. The first target rounds to 25,088. Extended stages require at least two distinct seeds and a prior promotion. Existing seeds resume from saved optimizer and policy checkpoints. Additional seeds start from the recorded configuration and train to the cumulative target. Resumption resets environment sampling and RNG state. The offline CLI requires an explicit budget argument for extended training.

### Replay and benchmarks

V7 keeps Hold, Buy, and Sell available every five minutes. Each Buy or Sell uses 25% of the available balance. Replays mark at the next close after executing at the next candle open. The standard case charges 10 basis points in fees and five in adverse slippage. Zero and double cost cases rerun policy inference under the corresponding portfolio state and costs.

Benchmark archives include cash, buy and hold, fixed 25/50/75% BTC allocations, SMA, RSI, random five-minute actions, trade-frequency-matched random actions, and an exposure-matched static allocation. The frequency match randomizes fill timing while matching episode fill count. Exposure matching uses the observed episode prices retrospectively to match actual mean marked BTC exposure. These matched baselines are retrospective diagnostics.

Frozen V4 seed 42 uses its original 12-hour decision clock and Coinbase candles aggregated to one hour. The Phase 12B slices overlap V4's Kraken refit dates, so its results are cross-venue and retrospective. The separately trained Coinbase 12-hour control uses the same feature snapshots, five-minute equity marks and execution costs as V7. Its cadence is the experimental change, with smaller rollout and batch sizes and matching discount horizons. Its training decisions and number of optimizer updates differ from the five-minute agents.

Regime metrics use the trailing 24-hour market return (rising above +1%, falling below −1%, sideways otherwise). High volatility is an overlapping label for trailing five-minute return standard deviation at least 0.2%. The first 24 hours have no trailing regime context. Sharpe and Sortino are annualized five-minute estimates from short slices. Degeneracy flags include a constant action, continuously near-zero or near-full exposure, exposure varying by at most one percentage point, or at least 144 fills per day.

## Observed dataset quality

| Measure | Result |
| --- | ---: |
| Calendar slots at five-minute UTC cadence | 315,648 |
| Source slots returned | 315,648 |
| Duplicates | 0 |
| Coinbase zero-volume candles excluded | 157 |
| Eligible candles | 315,491 |
| Contiguous segments | 7 |
| Longest contiguous segment | 109,031 bars |
| Published CSV size | 23,344,375 bytes |

Coinbase returned 157 zero-volume rows with flat OHLC. The raw page checkpoints preserve the source response. Those rows are excluded from simulation because the exchange reported no traded volume for that price. There are six gaps after the exclusion. Gap-aware features reset and episodes stay within usable contiguous segments. The dataset SHA-256 is `d45b5cf534b37ca38ea0d4d59e5144bb842407cad9888a64f9b502835d8fc124`. The page cache contains 1,096 daily checkpoints. The CSV and page cache use roughly 43 MiB on disk. The original 90-day CSV supplied its complete pages, leaving 1,006 daily pages for the API. The new download took about five minutes on this machine.

| Fold | Training ends and validation begins, UTC | Validation ends, exclusive UTC | Train / validation rows | 72-hour evaluation starts, UTC |
| --- | --- | --- | ---: | --- |
| 1 | 2024-02-19 09:35 | 2024-09-13 14:20 | 119,284 / 59,662 | 2024-03-20 00:00, 2024-05-26 00:00, 2024-08-12 12:00 |
| 2 | 2024-09-13 14:20 | 2025-04-08 19:10 | 178,946 / 59,661 | 2024-10-13 00:00, 2024-12-30 12:00, 2025-03-07 12:00 |
| 3 | 2025-04-08 19:10 | 2025-11-02 00:00 | 238,607 / 59,604 | 2025-05-08 12:00, 2025-07-16 12:00, 2025-09-23 00:00 |

All training windows start 2023-01-01 00:00 UTC. The V7 confirmation window is 2025-11-02 00:00 through 2026-01-01 00:00 UTC, exclusive at the end. [Dataset manifest](../runs/v7/phase12b/dataset.json) · [Design and fold normalizers](../runs/v7/phase12b/screening/design.json)

## Reproduction

The default dashboard reads `runs/v7/pilot` and `runs/v7/phase12b`. The fetch command preserves an existing published dataset. Repeating it before publication resumes from page checkpoints. The screen command resumes completed fold/seed runs and only runs the initial screen unless an extended budget is explicitly passed.

```bash
source .venv/bin/activate
python -m pip install -r requirements/requirements-terminal.txt
python -m cryptorl.v7 --directory runs/v7/phase12b fetch --start 2023-01-01 --end 2026-01-01
python -m cryptorl.v7 --directory runs/v7/phase12b screen --advance-to 25000 --seeds 42
python -m unittest discover -s tests -q
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

For a fresh reproduction from the verified local pages, copy the page cache to a new research directory and use that directory for both commands.

```bash
mkdir -p runs/v7/phase12b-repro
cp -R runs/v7/phase12b/coinbase-pages runs/v7/phase12b-repro/
python -m cryptorl.v7 --directory runs/v7/phase12b-repro fetch --start 2023-01-01 --end 2026-01-01
python -m cryptorl.v7 --directory runs/v7/phase12b-repro screen --advance-to 25000 --seeds 42
```

The dashboard adds Phase 12B fold, seed, episode, and cost selection. Each completed run has a replay archive with five-minute candlesticks, realized fills, actual portfolio marks, action probabilities, Hold streaks, risk and costs. The training view shows the registered coefficients, PPO diagnostics and reward-component magnitudes. It plots successive budgets when matching checkpoints are available. The original pilot remains selectable and its Control and Full scores are shown next to the selected calibrated policy, with each study's episode and budget identified.
## Completed screening results

Each row averages nine independent 72-hour replays across three folds, using initial seed 42. Policies returned percentages of their respective $10,000 initial equity. Cost scenarios use 0×, 1×, and 2× standard fees and slippage. Hold and BTC columns are mean action rate and mean marked exposure.

| Configuration | 0× net | 1× net | 2× net | 1× final equity | Hold | Fills/day | BTC | Worst drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 0.47% | -2.98% | -6.29% | $9,702.31 | 44.7% | 157.9 | 65.1% | 9.78% |
| T0.5 | 0.64% | -2.74% | -5.99% | $9,725.85 | 52.8% | 135.0 | 70.0% | 9.18% |
| T1 | 0.51% | -3.05% | -6.45% | $9,695.04 | 44.0% | 160.1 | 68.3% | 10.70% |
| T2 | 0.79% | -3.33% | -7.22% | $9,666.59 | 49.3% | 146.0 | 70.2% | 11.24% |
| T4 | 0.27% | -2.96% | -6.08% | $9,703.53 | 41.2% | 167.8 | 61.7% | 10.17% |
| F0.5 | 0.07% | -4.35% | -8.56% | $9,565.01 | 43.1% | 161.9 | 59.5% | 10.64% |
| F1 | 0.45% | -3.43% | -7.12% | $9,656.81 | 43.8% | 160.5 | 60.6% | 10.94% |
| F2 | 0.48% | -3.03% | -6.40% | $9,696.50 | 46.6% | 152.2 | 60.1% | 10.50% |
| F4 | 0.18% | -3.95% | -7.88% | $9,605.27 | 54.0% | 131.4 | 51.5% | 10.73% |
| T0.5F2 | -0.03% | -3.40% | -6.65% | $9,659.83 | 39.5% | 171.9 | 60.5% | 9.41% |
| T0.5F1 | 0.14% | -4.34% | -8.60% | $9,566.19 | 52.6% | 135.7 | 54.1% | 11.72% |
| T4F2 | 0.24% | -3.19% | -6.49% | $9,681.41 | 45.5% | 155.0 | 61.7% | 9.98% |
| T4F1 | 0.11% | -3.57% | -7.11% | $9,643.11 | 49.1% | 144.6 | 52.2% | 10.06% |
| T0.5-D | 0.99% | -2.21% | -5.28% | $9,779.23 | 36.7% | 180.9 | 63.8% | 10.59% |
| T0.5-L | 1.14% | -2.78% | -6.50% | $9,722.35 | 44.2% | 159.6 | 57.1% | 10.45% |
| T0.5-DL | 1.26% | -3.60% | -8.22% | $9,639.78 | 41.3% | 167.6 | 47.1% | 10.22% |
| T0.5-entropy-low | 0.32% | -3.83% | -7.80% | $9,617.14 | 40.7% | 168.7 | 57.5% | 9.85% |
| T0.5-entropy-decay | 0.67% | -3.61% | -7.68% | $9,639.17 | 48.9% | 145.3 | 61.5% | 11.83% |

| Configuration | Turnover | Fees | Slippage | Rapid reversals | Positive episodes | Flagged episodes | vs. exposure match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | 23.29× | $230.14 | $115.07 | 47.1 | 2/9 | 6/9 | -2.96% |
| T0.5 | 22.85× | $225.80 | $112.90 | 39.1 | 2/9 | 3/9 | -2.93% |
| T1 | 24.10× | $237.58 | $118.79 | 52.9 | 2/9 | 8/9 | -3.36% |
| T2 | 27.92× | $274.45 | $137.22 | 59.6 | 1/9 | 4/9 | -3.47% |
| T4 | 21.93× | $216.68 | $108.34 | 32.3 | 2/9 | 6/9 | -2.99% |
| F0.5 | 30.18× | $296.07 | $148.03 | 61.8 | 0/9 | 6/9 | -4.32% |
| F1 | 26.31× | $258.58 | $129.29 | 55.4 | 1/9 | 6/9 | -3.37% |
| F2 | 23.83× | $234.79 | $117.39 | 44.1 | 2/9 | 5/9 | -3.05% |
| F4 | 28.16× | $276.78 | $138.39 | 53.8 | 1/9 | 2/9 | -4.07% |
| T0.5F2 | 23.10× | $227.01 | $113.51 | 43.9 | 2/9 | 7/9 | -3.37% |
| T0.5F1 | 30.58× | $300.27 | $150.13 | 62.1 | 0/9 | 4/9 | -4.40% |
| T4F2 | 23.32× | $229.65 | $114.82 | 45.6 | 3/9 | 5/9 | -3.24% |
| T4F1 | 25.07× | $246.39 | $123.19 | 42.4 | 3/9 | 3/9 | -3.54% |
| T0.5-D | 21.49× | $213.04 | $106.52 | 34.6 | 3/9 | 6/9 | -2.39% |
| T0.5-L | 26.41× | $261.19 | $130.60 | 47.1 | 3/9 | 5/9 | -2.93% |
| T0.5-DL | 32.93× | $323.48 | $161.74 | 68.9 | 0/9 | 6/9 | -3.70% |
| T0.5-entropy-low | 28.31× | $277.62 | $138.81 | 60.6 | 2/9 | 6/9 | -3.96% |
| T0.5-entropy-decay | 28.97× | $284.92 | $142.46 | 53.1 | 1/9 | 6/9 | -3.69% |

**No configuration met the promotion criteria.** The highest mean standard-cost reward configuration was **T0.5-D** at **-2.21%**, versus **-2.98%** for Control and **0.00%** for cash. It recorded 42.8% Buy, 20.5% Sell, and 36.7% Hold decisions. Its frequency-matched and exposure-matched benchmarks averaged -9.53% and 0.18% respectively.

Across the selected episodes, the trailing regime labels cover 1,721 rising bars, 1,576 falling bars, 1,887 sideways bars, and 818 high-volatility bars. High volatility can overlap the other labels. Per-episode returns, trade intervals, Hold streak histograms, Sharpe, Sortino, action rates, replay steps and regime-specific rates are in the results and replay archives.

The isolated 0.5× turnover penalty lowered mean fills from 157.9 to 135.0 per day and improved net return by 0.24 percentage points against Control. Adding drawdown improved mean return by another 0.53 points and raised fill rate to 180.9 per day. Mean exposure fell from 70.0% to 63.8%. Its exposure-matched benchmark still returned +0.18%, 2.39 percentage points ahead of the policy. The combined downside penalties reduced mean exposure to 47.1% and returned −3.60%, 3.70 points below their exposure match. Low fixed entropy and entropy decay both lowered mean net return relative to the same turnover-only baseline.

### Behavior by market regime

| Variant | Regime | Bars | Hold | Fills/day | BTC exposure |
| --- | --- | ---: | ---: | ---: | ---: |
| Control | rising | 1,721 | 51.0% | 141.2 | 51.7% |
| Control | falling | 1,576 | 38.4% | 177.4 | 68.7% |
| Control | sideways | 1,887 | 47.5% | 151.2 | 77.7% |
| Control | high volatility | 818 | 33.7% | 190.8 | 60.4% |
| T0.5-D | rising | 1,721 | 44.3% | 160.3 | 54.7% |
| T0.5-D | falling | 1,576 | 36.5% | 182.9 | 64.6% |
| T0.5-D | sideways | 1,887 | 34.7% | 188.2 | 73.4% |
| T0.5-D | high volatility | 818 | 31.9% | 196.1 | 69.1% |
| T0.5-DL | rising | 1,721 | 47.6% | 150.8 | 38.5% |
| T0.5-DL | falling | 1,576 | 34.5% | 188.8 | 60.3% |
| T0.5-DL | sideways | 1,887 | 42.1% | 166.8 | 43.8% |
| T0.5-DL | high volatility | 818 | 30.1% | 201.4 | 69.7% |

### Common benchmarks

| Benchmark | 0× net | 1× net | 2× net | 1× BTC exposure |
| --- | ---: | ---: | ---: | ---: |
| frozen_v4_seed42 | 0.15% | 0.08% | 0.01% | 29.8% |
| coinbase_12h_control | 0.03% | -0.04% | -0.12% | 23.1% |
| cash | 0.00% | 0.00% | 0.00% | 0.0% |
| buy_hold | 0.51% | 0.36% | 0.21% | 100.0% |
| fixed25 | 0.13% | 0.09% | 0.05% | 25.1% |
| fixed50 | 0.26% | 0.18% | 0.11% | 50.1% |
| fixed75 | 0.38% | 0.27% | 0.16% | 75.1% |
| sma | 0.41% | -14.41% | -27.01% | 50.5% |
| rsi | 0.30% | -1.38% | -3.04% | 47.0% |
| random5 | 0.30% | -9.82% | -18.92% | 47.1% |

### Reward scale and PPO diagnostics

Distributions below summarize training telemetry. Return and advantage values are in reward units, where a base reward of 1 is 100 × a log equity ratio of 0.01. Quantiles shown are medians of the three fold-level estimates.

| Variant | Base p10 / p50 / p90 | Positive median | Negative median | Filled turnover median | DD increment median | Shaped reward p10 / p50 / p90 | Last advantage p10 / p50 / p90 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Control | -0.09159 / -0.00827 / 0.07138 | 0.03257 | -0.03689 | 0.09869 | 0.00035 | -0.09159 / -0.00827 / 0.07138 | -0.4575 / 0.1390 / 0.6294 |
| T0.5-D | -0.08480 / -0.00447 / 0.06709 | 0.02878 | -0.03289 | 0.09508 | 0.00032 | -0.09914 / -0.00609 / 0.06607 | -0.2810 / 0.2431 / 0.6436 |
| T0.5 | -0.09063 / -0.00809 / 0.06770 | 0.03244 | -0.03717 | 0.10906 | 0.00035 | -0.09230 / -0.00941 / 0.06693 | -0.4643 / 0.1268 / 0.7791 |
| T0.5-DL | -0.07292 / -0.00461 / 0.05053 | 0.02054 | -0.02556 | 0.09609 | 0.00025 | -0.09674 / -0.00697 / 0.04913 | -0.3272 / 0.1404 / 0.9784 |

| Variant | Turnover penalty / absolute base | Frequency / absolute base | Drawdown / absolute base | Asymmetric loss / absolute base |
| --- | ---: | ---: | ---: | ---: |
| Control | 0.00% | 0.00% | 0.00% | 0.00% |
| T0.5 | 2.62% | 0.00% | 0.00% | 0.00% |
| T1 | 4.94% | 0.00% | 0.00% | 0.00% |
| T2 | 10.64% | 0.00% | 0.00% | 0.00% |
| T4 | 19.98% | 0.00% | 0.00% | 0.00% |
| F0.5 | 0.00% | 3.27% | 0.00% | 0.00% |
| F1 | 0.00% | 6.10% | 0.00% | 0.00% |
| F2 | 0.00% | 12.52% | 0.00% | 0.00% |
| F4 | 0.00% | 26.19% | 0.00% | 0.00% |
| T0.5F2 | 2.44% | 13.10% | 0.00% | 0.00% |
| T0.5F1 | 2.71% | 5.99% | 0.00% | 0.00% |
| T4F2 | 20.57% | 13.21% | 0.00% | 0.00% |
| T4F1 | 22.01% | 6.80% | 0.00% | 0.00% |
| T0.5-D | 2.62% | 0.00% | 8.72% | 0.00% |
| T0.5-L | 2.56% | 0.00% | 0.00% | 9.00% |
| T0.5-DL | 3.16% | 0.00% | 8.95% | 9.26% |
| T0.5-entropy-low | 2.40% | 0.00% | 0.00% | 0.00% |
| T0.5-entropy-decay | 2.90% | 0.00% | 0.00% | 0.00% |

The largest isolated penalties reached 20.0% of absolute base reward for turnover and 26.2% for frequency. Shaping did not dominate cumulative absolute base reward in these runs. It can still dominate individual small-return decisions when a fill occurs.

| Variant | PPO policy loss | PPO value loss | Entropy (nats) | Approx. KL | Explained variance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | -0.02812 | 0.08522 | 0.72895 | 0.00912 | -0.71472 |
| T0.5-D | -0.03085 | 0.12249 | 0.72470 | 0.01228 | -0.76876 |
| T0.5 | -0.02648 | 0.20622 | 0.81708 | 0.01065 | -0.78858 |
| T0.5-DL | -0.02413 | 0.21336 | 0.79593 | 0.01139 | -0.26172 |
| T0.5-entropy-low | -0.03300 | 0.08424 | 0.68302 | 0.01279 | -0.63577 |
| T0.5-entropy-decay | -0.02613 | 0.15662 | 0.72115 | 0.00933 | -0.22426 |

### Exact screened configurations

| Variant | Turnover | Frequency | Drawdown | Asymmetric loss | Entropy |
| --- | ---: | ---: | ---: | ---: | --- |
| Control | 0 | 0 | 0 | 0 | 0.010 |
| T0.5 | 0.0207925 | 0 | 0 | 0 | 0.010 |
| T1 | 0.041585 | 0 | 0 | 0 | 0.010 |
| T2 | 0.08317 | 0 | 0 | 0 | 0.010 |
| T4 | 0.16634 | 0 | 0 | 0 | 0.010 |
| F0.5 | 0 | 0.0025735 | 0 | 0 | 0.010 |
| F1 | 0 | 0.005147 | 0 | 0 | 0.010 |
| F2 | 0 | 0.010294 | 0 | 0 | 0.010 |
| F4 | 0 | 0.020588 | 0 | 0 | 0.010 |
| T0.5F2 | 0.0207925 | 0.010294 | 0 | 0 | 0.010 |
| T0.5F1 | 0.0207925 | 0.005147 | 0 | 0 | 0.010 |
| T4F2 | 0.16634 | 0.010294 | 0 | 0 | 0.010 |
| T4F1 | 0.16634 | 0.005147 | 0 | 0 | 0.010 |
| T0.5-D | 0.0207925 | 0 | 15.2853 | 0 | 0.010 |
| T0.5-L | 0.0207925 | 0 | 0 | 0.15 | 0.010 |
| T0.5-DL | 0.0207925 | 0 | 15.2853 | 0.15 | 0.010 |
| T0.5-entropy-low | 0.0207925 | 0 | 0 | 0 | 0.001 |
| T0.5-entropy-decay | 0.0207925 | 0 | 0 | 0 | 0.010 → 0.001 |

### Runtime, artifacts and limitations

The screen completed 54 five-minute PPO runs in 13.9 minutes after feature preparation, at 25,088 decisions each. Median PPO learning time was 5.92 seconds per run, for 5.3 minutes of aggregate PPO time, plus three independently trained Coinbase controls at 176 twelve-hour decisions each, feature preparation, replay, and compression. The full research directory contains 335 MiB of files including candles, page checkpoints, telemetry, and models.

At the measured median throughput, training-only estimates per run are 24 seconds to about 100,000 decisions, 71 seconds to about 300,000, and 4.8 minutes to 1,216,512. These are linear extrapolations. The 63-run full-budget batch would require approximately 5.0 serial CPU hours of PPO alone. Extended budgets, V7 confirmation, and the 63-run batch were left pending.

The automated suite passed 95 tests. The dataset was rebuilt from the page cache with network I/O blocked and matched its published SHA-256. Streamlit smoke tests exercised the pilot and Phase 12B, the fold and cost selectors, and replay stepping.

The evidence covers one seed, one venue, and nine retrospective development episodes. Execution uses observed opens and fixed adverse slippage. Variable spreads, queue position, latency, and market impact are unmodeled. Simulated policy returns and annualized risk measures can change on longer, independent samples. Frozen V4 comparisons overlap its training dates.

[All per-episode scores](../runs/v7/phase12b/screening/25000/results.json) · [Reward coefficients and promotion scores](../runs/v7/phase12b/screening/25000/summary.json) · [Entropy comparison](../runs/v7/phase12b/screening/25000/entropy-comparison.json) · [Checkpoints, learning diagnostics and replays](../runs/v7/phase12b/screening/25000)

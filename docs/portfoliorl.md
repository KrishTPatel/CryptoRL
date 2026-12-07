# PortfolioRL technical report

PortfolioRL manages a configurable portfolio of US ETFs and cash with a single long-only PPO policy. The initial assets are SPY, QQQ, TLT, and GLD. Each evaluation starts with $10,000.

## Data and isolation

Yahoo Finance supplied **4,024 common daily sessions per ETF**, from January 4, 2010 through December 31, 2025. The data matched the XNYS session calendar, including holidays and early closes, with zero gaps, duplicates, or invalid prices. The downloader caches each source response and retries transient failures. The data manifest records source and CSV SHA-256 digests, dates, counts, and corporate events. [Dataset manifest](../runs/etf/dataset.json)

| Partition | Dates | Sessions |
| --- | --- | ---: |
| Training | 2010–2018 | 2,264 |
| Development | 2019–2021 | 757 |
| Frozen test | 2022–2025 | 1,003 |

All OHLC fields use the same adjustment factor, Yahoo adjusted close divided by quoted close. Listed splits are already reflected in the vendor OHLC series, and distributions enter through the adjustment factor. The ledger uses adjusted fractional units and never credits a second cash distribution. This total-return approximation omits taxes, actual dividend payment dates, and broker lot handling. Adjusted prices are synthetic equivalents of traded prices, with returns and weight calculations invariant to a constant rescaling of each asset. [Yahoo adjusted-close methodology](https://help.yahoo.com/kb/SLN28256.html)

The training entry point opens only training and development partitions. The selected cohort, universe, dataset digests, normalizer, code, costs, benchmark definitions, and pass criteria were sealed before the reserved ETF evaluate command opened its partition. The final command refuses to publish a second final result into the same research directory. [Frozen manifest](../runs/etf/freeze.json)

## Policy and execution

- **Observation.** 50 floats for four ETFs. Each ETF contributes daily, 5-, 20-, and 60-session close returns, close relative to SMA20, RSI14 based on rolling gain and loss totals, relative MACD histogram using bounded 12/26/9 exponential windows, 20-session realized volatility, volume relative to its 20-session average, and 20-session return relative to the universe average. The remaining 10 values are five current weights including cash, log portfolio growth, drawdown, exponential averages of recent turnover and cost fraction (0.1 update weight), and sessions since a fill capped at 252. MACD requires 174 completed sessions. Replay reads the previous 200 bars for warm-up and scores from the first session of its partition. Market features are z-scored with 2010–2018 statistics. The compact initial schema omits Bollinger Bands and pairwise correlations.
- **Action.** The Gaussian MLP emits a vector clipped to the `[-1,1]` box. Euclidean simplex projection maps asset and cash signals to weights `w_i = max(s_i − θ, 0)` with `Σw_i = 1`. The final coordinate maps to `max(a, 0)` for rebalance intensity. A nonpositive intensity preserves every holding exactly. The projection represents 100% cash and individual-asset allocations. There are no cooldowns, quotas, or forced trades.
- **Execution.** The decision uses a completed close. The next session's open sets equity and buy/sell quantities for the already committed target and intensity. Existing positions earn overnight returns. Sales fund purchases, with purchases scaled to available cash including fees and adverse slippage. The next close marks equity. The standard cost uses 2.5 bps commission and 2.5 bps adverse slippage, with 0× and 2× reruns. This is an idealized next-open allocation order. Opening liquidity, variable spreads, and order queue positions are unmodeled.
- **Optimization.** Standard Stable-Baselines3 PPO, separate 64×64 tanh actor and critic, diagonal Gaussian actions, learning rate 0.0003, gamma 0.995, GAE lambda 0.95, entropy 0.005, batch 128, rollout 512, clip 0.20, and ten epochs per update. The discount and combined gamma/GAE e-folding horizons are about 200 and 18 trading sessions. Training sampled chronological 252-decision episodes within the training partition. Checkpoint decisions are repeated samples from the same historical sessions.
- **Reward.** Base is 100 times net log equity growth. In a 756-decision training-only audit, median nonzero absolute base reward was 0.3324, median filled turnover was 0.4325, and median positive drawdown increment was 0.00308. B adds a turnover coefficient of 0.115281 and C adds a drawdown-increment coefficient of 16.201199 as well. A uses net growth alone. The limited R ablation adds a 0.25 penalty on shortfall against same-session gross equal-weight log growth to B. Shaping changes the learning signal alone.
- **Selection.** Rank seed cohorts by mean development Sharpe plus half mean CAGR minus one quarter mean max drawdown. Compare all three seeds at 25,088 decisions. Extend B and C to 50,176 decisions and promote further only if development ranking improves. B at 25,088 finished first, so the 100,000 and 250,000 targets were left unused. The same development window governs selection and three annual slices show its regime sensitivity. The held-out outcomes did not feed back into training.
- **Benchmarks and metrics.** ETFs and policies use the same next-open unit accounting and costs. The monthly momentum benchmark equal-weights the top two positive trailing 60-session performers, with unused exposure in cash. Monthly 60/40 holds SPY and TLT. Annualization uses 252 trading sessions, 21 sessions per month, and a zero risk-free rate. Rising/falling regimes use trailing 20-session gross equal-weight returns above +1% or below −1%.

The prespecified final criteria were positive mean return with two positive seeds, Sharpe at least monthly equal weight, CAGR within two percentage points of that benchmark, every seed under 30% max drawdown and mean drawdown within five points of the benchmark, mean costs at most 5% of initial capital, at least two seeds with eight rebalances and five-percentage-point weight dispersion, and positive mean return at double costs.

## Run and reproduce

```bash
source .venv/bin/activate
python -m pip install -r requirements/requirements-etf.txt
python -m cryptorl.etf fetch
python scripts/run_app.py
```

To reproduce in a fresh directory with the same cached provider snapshot:

```bash
mkdir -p runs/etf-reproduction
cp -R runs/etf/source runs/etf-reproduction/
python -m cryptorl.etf --directory runs/etf-reproduction fetch
python -m cryptorl.etf --directory runs/etf-reproduction develop --max-budget 100000
python -m cryptorl.etf --directory runs/etf-reproduction freeze
python -m cryptorl.etf --directory runs/etf-reproduction final
python -m unittest discover -s tests -q
```

The dashboard defaults to frozen evaluation and offers checkpoint and benchmark selection, three cost cases, timeline scrubbing, playback controls, asset prices and execution markers, allocation history, actual open weight changes, costs and PPO diagnostics. All replay plots use saved market marks and policy actions.

The forward paper ledger starts at $10,000 using the frozen seed-42 checkpoint by default. The initialized account verified 289 common recent sessions through December 4, 2026. Every new action is queued for a future XNYS open and marked only when the daily feed confirms the session, at least 45 minutes following the exchange close. Missing data fail the tick and missed decisions stay unfilled. A queued opening fill is recorded as a simulated execution when the completed daily bar arrives. The paper process is started explicitly and the dashboard reads its persistent ledger.

```bash
python -m cryptorl.etf.paper --watch
```

## Development results

Net returns use common 2019–2021 sessions. Each checkpoint is the same seed before or after another rollout-aligned training increment.

| Checkpoint | Decisions | 0× net | 1× net | 2× net | 1× Sharpe | 1× rebalances |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A-42-25000 | 25,088 | 49.54% | 44.45% | 39.53% | 0.844 | 396 |
| A-123-25000 | 25,088 | 111.90% | 105.33% | 99.00% | 1.703 | 327 |
| A-456-25000 | 25,088 | 64.64% | 62.05% | 59.51% | 1.502 | 305 |
| B-42-25000 | 25,088 | 80.56% | 79.89% | 79.22% | 1.669 | 73 |
| B-123-25000 | 25,088 | 104.40% | 101.50% | 98.65% | 1.687 | 161 |
| B-456-25000 | 25,088 | 114.45% | 113.70% | 112.96% | 1.685 | 97 |
| C-42-25000 | 25,088 | 80.66% | 80.28% | 79.90% | 1.385 | 47 |
| C-123-25000 | 25,088 | 91.56% | 89.20% | 86.87% | 1.609 | 158 |
| C-456-25000 | 25,088 | 107.44% | 106.18% | 104.94% | 1.538 | 110 |
| R-42-25000 | 25,088 | 74.28% | 73.69% | 73.10% | 1.242 | 64 |
| R-123-25000 | 25,088 | 102.32% | 99.62% | 96.95% | 1.630 | 159 |
| R-456-25000 | 25,088 | 108.56% | 107.61% | 106.67% | 1.488 | 96 |
| B-42-50000 | 50,176 | 73.05% | 72.33% | 71.61% | 1.378 | 59 |
| B-123-50000 | 50,176 | 132.60% | 128.29% | 123.65% | 1.926 | 151 |
| B-456-50000 | 50,176 | 120.96% | 118.48% | 116.02% | 1.614 | 108 |
| C-42-50000 | 50,176 | 66.46% | 65.87% | 65.28% | 1.185 | 54 |
| C-123-50000 | 50,176 | 88.81% | 85.54% | 82.33% | 1.358 | 142 |
| C-456-50000 | 50,176 | 85.29% | 81.57% | 77.92% | 1.330 | 141 |

Development monthly equal weight returned 81.89% at a Sharpe of 1.732. The selected PPO policy has 15,309 trainable parameters per seed.

| Standard costs | 2019 | 2020 | 2021 |
| --- | ---: | ---: | ---: |
| B-42-25000 | 11.34% | 35.48% | 19.25% |
| B-123-25000 | 35.03% | 33.49% | 11.79% |
| B-456-25000 | 23.64% | 44.82% | 19.34% |
| Monthly equal weight | 27.17% | 28.68% | 11.15% |

## Frozen 2022–2025 evaluation

**The selected cohort passed all six frozen criteria.** All three seeds finished positive under standard and double costs.

| Series | 0× net | 1× net | 2× net | 1× CAGR | 1× Sharpe | 1× Max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B-42-25000 | 54.55% | 53.51% | 52.46% | 11.37% | 0.837 | 20.91% |
| B-123-25000 | 49.85% | 48.71% | 47.57% | 10.48% | 0.795 | 17.40% |
| B-456-25000 | 54.32% | 52.88% | 51.45% | 11.25% | 0.713 | 29.48% |
| Cash | 0.00% | 0.00% | 0.00% | 0.00% | — | 0.00% |
| SPY buy and hold | 51.36% | 51.28% | 51.20% | 10.96% | 0.668 | 24.50% |
| QQQ buy and hold | 57.87% | 57.79% | 57.72% | 12.14% | 0.603 | 34.83% |
| Equal buy and hold | 53.12% | 53.05% | 52.97% | 11.28% | 0.894 | 24.88% |
| Monthly equal weight | 43.31% | 43.16% | 43.00% | 9.43% | 0.771 | 25.01% |
| Monthly 60-40 | 11.61% | 11.51% | 11.41% | 2.78% | 0.274 | 27.03% |
| Monthly momentum | 64.09% | 61.87% | 59.69% | 12.86% | 1.000 | 13.45% |

| Frozen PPO at standard costs | Ending equity | Volatility | Sortino | Calmar | Cost USD | Turnover | Trades | Rebalances/month | Longest no-trade streak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B-42-25000 | 15,350.54 | 14.03% | 1.227 | 0.544 | 72.32 | 13.47× | 549 | 2.91 | 74 |
| B-123-25000 | 14,870.56 | 13.73% | 1.158 | 0.603 | 77.07 | 15.52× | 643 | 3.41 | 161 |
| B-456-25000 | 15,287.70 | 16.97% | 1.038 | 0.382 | 87.82 | 19.23× | 826 | 4.33 | 90 |

| Held-out average weights | SPY | QQQ | TLT | GLD | Cash | Exact zero-intensity sessions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B-42-25000 | 28.99% | 30.27% | 9.71% | 20.64% | 10.40% | 864 |
| B-123-25000 | 28.83% | 27.36% | 8.26% | 11.58% | 23.97% | 840 |
| B-456-25000 | 45.16% | 32.48% | 4.20% | 9.33% | 8.84% | 796 |

The three-seed mean net return was **51.70%**, mean CAGR **11.04%**, and mean Sharpe **0.782**. Monthly equal weight returned **43.16%** with Sharpe **0.771**. Monthly momentum returned **61.87%** with Sharpe **1.000** and a **13.45%** drawdown, ahead of the PPO cohort on all three measures. Equal-weight buy-and-hold also achieved a higher Sharpe. PPO used different allocations and paused trading for long stretches, while the test leaves the incremental contribution of allocation timing versus passive asset exposure unresolved.

Double costs lowered PPO mean net return to **50.49%**. The lowest-cost seed spent $72.32 in execution costs over four years. Compared with A at the first budget, B reduced development rebalances from 343 to 110 on average. All final seeds chose exact zero intensity on 796–864 out of 1,003 decisions, so the separate gate experiment was unnecessary.

The 18 PPO learning increments took 101.9 seconds of single-thread Apple Silicon CPU time, excluding replay and serialization. Verified 105 replay archives against published results, dates, cash and position constraints, and marked equity. All 105 automated tests passed, including the archived Bitcoin suite and the new ETF accounting and paper scheduling tests. The dashboard smoke test covered both periods, checkpoint and cost selection, and replay stepping.

The experiment uses four surviving US ETFs, one shared development split, one held-out four-year window, and simulated fills. Seed agreement captures optimization sensitivity on the same market history. It offers limited evidence about performance on new investment universes or future market regimes.

[Development runs and benchmarks](../runs/etf/development/results.json) · [Selection scores](../runs/etf/development/selection.json) · [Frozen results, full metrics, and benchmark comparisons](../runs/etf/final/results.json) · [Per-session allocation and fill histories](../runs/etf/final)

## Platform update and frozen-cohort analysis

The default launcher runs an independent market-data and paper engine and a read-only dark terminal. The Bitcoin chart styling, candlestick renderer and interaction patterns are shared. The original paper ledger retained its seed-42 checkpoint and every byte through migration. The other two seeds have independent $10,000 accounts.

### Monitoring and execution

Yahoo Finance supplied all four instruments and 1m, 5m, 15m, 60m and daily bars. The chart service retries across two Yahoo hosts, caches responses, and marks stale or unavailable quotes. No credentials are required. Yahoo delays vary by exchange. The public chart API offers no service-level guarantee or reliable bid/ask quotes, and the app treats its prices as delayed or cached. Continue to use the data within provider terms. Alpaca can provide an authenticated IEX or SIP market-data feed, subject to feed coverage and account entitlements. It is documented as an alternative and is inactive in this launcher. [Yahoo data coverage](https://help.yahoo.com/kb/finance/article-exchanges-data-delays-sln2310.html) · [Alpaca market data plans](https://docs.alpaca.markets/us/docs/about-market-data-api)

The watchlist uses indicative marks while the daily-only ledger uses independently verified adjusted opening and closing bars. On December 5 the engine verified December 4 closing quotes for SPY $728.08, QQQ $654.41, TLT $80.51 and GLD $346.91 at 4:00 p.m. ET. The market was closed and those prices were correctly labeled cached. Intraday quotes affect visual marks alone and cannot authorize a fill.

The seed-42 decision was recorded on December 5 at 11:52 a.m. ET using the completed December 4 session. December 7 at 9:30 a.m. ET is its modeled execution slot. Its sixth clipped action is −0.354743, so transformed intensity is zero and the opening event should register a Hold. The next inference is due December 7 at or after 4:45 p.m. ET when all four daily candles are verified. A nonzero action then targets the December 8 open. Actual live-session execution remains pending. Diagnostic tests used isolated accounts and fixed data.

Each account commits positions, cash, snapshots, and fills as an atomic local ledger update under a file lock. Date-keyed decisions and fills make restarts idempotent. A missing verified daily bar delays settlement. A preexisting decision may be confirmed later at its original modeled open only when the exact session's completed data pass validation. Sessions missed before an action was queued are recorded as skips, with no backfilled decision. Daily benchmark curves start from each account's first modeled session under the same market and cost conventions.

```bash
python scripts/run_app.py --etf --all-models --port 8512
python scripts/run_app.py --etf --dashboard-only --port 8512
python scripts/run_app.py --etf --replay-only --port 8512
python scripts/run_app.py --bitcoin-archive --all-models
```

### Reconciled performance attribution

Attribution uses previous adjusted shares times the overnight open gap plus post-fill shares times the open-to-close price change. The independent fee and slippage deduction reconciles to marked equity on every replay session within one ten-millionth of a dollar. Cash earned zero yield in the protocol. Asset P/L combines exposure and price movement, so the method gives no causal timing credit to PPO.

| Series | SPY USD | QQQ USD | TLT USD | GLD USD | Cash USD | Costs USD | Net P/L USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B-42-25000 | 1,701.92 | 1,938.48 | -322.75 | 2,105.21 | 0.00 | -72.32 | 5,350.54 |
| B-123-25000 | 2,756.37 | 599.60 | -205.04 | 1,796.70 | 0.00 | -77.07 | 4,870.56 |
| B-456-25000 | 2,301.48 | 2,215.94 | -257.90 | 1,116.00 | 0.00 | -87.82 | 5,287.70 |
| Monthly momentum | 1,168.74 | 2,650.24 | -1,116.69 | 3,638.57 | 0.00 | -153.54 | 6,187.31 |
| PPO mean | 2,253.26 | 1,584.68 | -261.90 | 1,672.63 | 0.00 | -79.07 | 5,169.60 |

### Annual diagnostics

| Calendar year | Series | Return | Drawdown | SPY | QQQ | TLT | GLD | Cash | Turnover | Costs USD | Rebalances | Zero intensity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | B-42-25000 | -14.5% | 20.9% | 40.1% | 20.6% | 7.6% | 19.7% | 12.0% | 4.98× | 23.11 | 49 | 80.5% |
| 2022 | B-123-25000 | -11.4% | 17.4% | 9.1% | 44.1% | 2.2% | 7.4% | 37.3% | 7.37× | 33.32 | 71 | 71.7% |
| 2022 | B-456-25000 | -19.9% | 29.5% | 37.7% | 36.3% | 2.9% | 12.6% | 10.5% | 12.81× | 55.09 | 122 | 51.4% |
| 2022 | Monthly momentum | -7.5% | 13.4% | 8.1% | 3.9% | 0.0% | 37.3% | 50.6% | 5.00× | 23.77 | 4 | 95.2% |
| 2023 | B-42-25000 | 26.2% | 8.4% | 27.2% | 37.9% | 7.0% | 19.6% | 8.3% | 2.89× | 13.81 | 32 | 87.2% |
| 2023 | B-123-25000 | 17.1% | 7.9% | 37.6% | 9.1% | 14.6% | 8.3% | 30.4% | 3.44× | 16.60 | 48 | 80.8% |
| 2023 | B-456-25000 | 25.9% | 10.4% | 57.8% | 23.0% | 5.5% | 6.9% | 6.8% | 3.94× | 17.39 | 43 | 82.8% |
| 2023 | Monthly momentum | 18.6% | 8.8% | 20.4% | 33.8% | 3.8% | 33.2% | 8.8% | 8.09× | 41.04 | 12 | 95.2% |
| 2024 | B-42-25000 | 18.0% | 5.0% | 16.1% | 32.4% | 14.9% | 25.1% | 11.6% | 3.41× | 20.93 | 35 | 86.1% |
| 2024 | B-123-25000 | 18.6% | 6.4% | 25.6% | 28.8% | 10.9% | 20.4% | 14.3% | 3.55× | 20.17 | 24 | 90.5% |
| 2024 | B-456-25000 | 20.9% | 7.2% | 43.7% | 27.5% | 3.8% | 13.1% | 11.9% | 0.27× | 1.50 | 7 | 97.2% |
| 2024 | Monthly momentum | 11.9% | 10.7% | 37.3% | 33.6% | 8.5% | 20.6% | 0.0% | 8.04× | 47.52 | 12 | 95.2% |
| 2025 | B-42-25000 | 20.6% | 14.5% | 32.6% | 30.2% | 9.3% | 18.1% | 9.8% | 2.20× | 14.47 | 23 | 90.8% |
| 2025 | B-123-25000 | 20.8% | 14.3% | 43.1% | 27.4% | 5.2% | 10.2% | 14.0% | 1.15× | 6.99 | 20 | 92.0% |
| 2025 | B-456-25000 | 25.5% | 16.1% | 41.4% | 43.2% | 4.6% | 4.7% | 6.1% | 2.21× | 13.84 | 35 | 86.0% |
| 2025 | Monthly momentum | 31.8% | 5.9% | 20.6% | 37.3% | 8.2% | 33.9% | 0.0% | 6.11× | 41.22 | 12 | 95.2% |

PPO averaged −15.3% in 2022 while momentum returned −7.5%. Momentum carried 50.6% cash that year, against 19.9% for the cohort. PPO led in 2023 and 2024. Momentum regained the lead in 2025 with +31.8%, against +22.3% for PPO, and earned $3,638.57 in GLD P/L across the full holdout versus $1,672.63 for PPO. Momentum had a larger turnover and cost bill ($153.54 versus PPO’s $79.07 mean), so lower PPO fees explain neither momentum’s better final return nor its better drawdown. Timing, allocation and market appreciation remain intertwined.

### Patience and market regimes

| Seed | Exact zero intensity | Rebalances | Mean / median gap | Longest no-fill streak | Traded notional p50 / p90 | Intensity at lower action clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 86.1% | 139 | 7.17 / 2 | 74 | $802 / $2,174 | 8 |
| 123 | 83.7% | 163 | 5.08 / 1 | 161 | $634 / $2,131 | 107 |
| 456 | 79.4% | 207 | 4.57 / 1 | 90 | $660 / $1,930 | 19 |

All positive-intensity policy decisions produced fills in this replay. Exact zero intensity covered 79.4%–86.1% of sessions. The hard clip at −1 occurred on only 8, 107, and 19 of the 1,003 sessions, so most no-trade actions came from the interior nonpositive intensity region. The archived actions are post-box-clipping policy outputs, which do not reveal the unbounded Gaussian signal at the clipped observations.

Trailing 20-session signals end at the decision close. High volatility is at least 20% annualized, and low volatility is below 12%. All seeds traded more often in high volatility (18.5%–44.4% of sessions) than low volatility (3.9%–9.4%) and in falling equity regimes (17.1%–39.8%) than rising regimes (11.6%–13.2%). There were 6, 9 and 10 rebalances involving at least 25% gross turnover. Seeds 123 and 456 saw higher trailing equity volatility before those major rebalances, while seed 42 had a stronger rising-market signal. The bond and gold regime panels show inconsistent seed-level responses, so the data support observed state dependence without identifying a single strategy shared by the cohort.

In the controlled development comparison at 25,088 decisions, the turnover-penalty cohort averaged 110 rebalances versus 343 for net-growth-only training. The shared seeds, training budget and replay dates support a reduction in trading under that design. They do not establish future outperformance or show what the net-growth-only policy would have done on the reserved ETF window.

[Repository migration guide](repository_migration.md) · [Frozen replay and attribution UI](http://127.0.0.1:8512)

### Recorded fill examples

Seed 42 bought 0.069249 adjusted SPY units at $449.9028 on the January 4, 2022 open after its January 3 decision. It sold 0.345792 adjusted SPY units at $421.7055 on the February 11, 2022 open after its February 10 decision. These marks come from the frozen standard-cost replay. [Fill markers](screenshots/replay-fills.png) · [Live terminal](screenshots/live-terminal.png) · [Asset monitoring](screenshots/asset-monitoring.png) · [Allocation timeline](screenshots/allocation-history.png) · [Research summary](screenshots/research-results.png)

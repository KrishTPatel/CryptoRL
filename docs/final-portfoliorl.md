# PortfolioRL final technical guide

## Final checkpoint and model specification

The application resolves the three original TQC seeds 42, 123 and 456 from the locked [V11 protocol](../runs/etf_v11/independent/frozen-protocol.json). The files remain in their original V8 experiment folders. No checkpoint is copied or retrained. The registry verifies every checkpoint SHA-256, the normalizer file and canonical content digests, and the V11 protocol digest. Loading checks the 50-dimensional observation, six-dimensional bounded action, squashed deterministic inference interface, and seed.

| Component | Checkpoint implementation |
| --- | --- |
| Actor | 50 → 64 tanh → 64 tanh, then separate six-dimensional mean and log-standard-deviation heads |
| Actor parameters | 8,204 |
| Critics | Two networks, each 56 → 64 tanh → 64 tanh → 15 quantiles |
| Critic parameters | 17,566 combined, plus 17,566 in target copies |
| Trainable policy network weights | 25,770 across the actor and two online critics, plus a separately optimized temperature scalar during training |
| Distributional target | 30 target quantiles, with two per critic discarded from the merged upper tail |
| Optimization | Adam at 0.0003, discount 0.995, Polyak coefficient 0.005, target update every gradient step |
| Replay | 100,000 transitions, 128-item minibatches, learning starts after 2,048 decisions |
| Update cadence | One gradient step every four environment decisions, 24,576 update cycles at 100,352 decisions |
| Entropy | Initial automatic coefficient 0.1, target entropy −6 |
| Normalizer fit cutoff | December 31, 2018 |

The input order follows the frozen ETF slots. Each ETF supplies 1-, 5-, 20- and 60-session returns, 20-session moving-average deviation, RSI, relative MACD histogram, 20-session volatility, relative volume and relative strength. The ten portfolio fields are five allocation weights, log equity relative to starting capital, drawdown, smoothed turnover, smoothed cost and scaled trade age. The registry uses the frozen training moments for market fields. Portfolio fields reflect the actual account. No feature moments are refitted in the terminal.

The actor’s deterministic mean is squashed and mapped to the original bounded action. Euclidean simplex projection converts the first five outputs to SPY, QQQ, TLT, GLD and USD target weights. The positive part of the last signal controls the fraction of the target-minus-current change. Nonpositive intensity is exact Hold. TQC’s entropy and distributional value computations belong to training. They do not affect settlement or appear as explanations of the live policy.

The training reward is `100 * log(new_equity / prior_equity) - 0.1152814100828903 * gross_turnover`. Equity is net of costs. Gross turnover divides traded reference notional by pretrade equity. The original code and archived configurations remain authoritative.

## Monitoring and paper execution

The app has two separate data streams.

1. Delayed Yahoo monitoring quotes and chart intervals are cached independently of orders. The watchlist shows source timestamps and labels stale, delayed and cached data. Intraday marks are indicative.
2. Completed daily bars must end on the eligible XNYS session and pass the registered continuity and OHLC checks. The scheduler uses the exchange calendar, including holidays and early closes. It allows the existing 45-minute post-close publishing interval. The next-open order is queued before that open. Settlement is recorded after the provider supplies that session’s verified completed daily bar, using the session’s opening price for execution and closing price for the portfolio mark.

Execution sells before buying, scales buys to keep cash nonnegative, and stores adjusted fractional shares, basis, cash, turnover, realized and unrealized values, fees and slippage. Standard costs are 0.025% commission and 0.025% adverse slippage. If a session was missed with no valid queued action, recovery observes the missed mark without inventing a historical order. Same-session restart returns the existing record. Per-account locking and atomic JSON replacement protect state and preserve the full event history.

Each final TQC account is initialized with $10,000 cash, zero holdings and a real session start timestamp. The first verified completed-session observation can queue a future order. The application does not import V11 holdings, profits or fills. The original frozen PPO files under `runs/etf` are read by the dashboard. The default application writes only under `runs/etf_final`; legacy opt-in launcher flags select the original engine.

## Launch and demonstration

- `python scripts/run_app.py` starts the TQC scheduler and dashboard on localhost port 8518.
- `python scripts/run_app.py --offline` starts only the dashboard with verified V11 research views.
- `python scripts/run_app.py --dashboard-only` opens all views without starting a scheduler.

For a short demonstration, begin in **Historical Replay** with TQC at standard costs and display the mean PPO250k and SPY benchmark curves. Press Play at two sessions per second for about two minutes. Pause to inspect an archived fill, allocation, cost or decision. Use **Research Results** to show the full benchmark panel and uncertainty after the replay. Screenshots come from the functioning local dashboard and mark the historical views separately from live paper values.

Exact package registrations are [requirements-etf.txt](../requirements/requirements-etf.txt), [requirements-terminal.txt](../requirements/requirements-terminal.txt), [requirements-recurrent.txt](../requirements/requirements-recurrent.txt), [requirements-ppo.txt](../requirements/requirements-ppo.txt), [requirements-dashboard.txt](../requirements/requirements-dashboard.txt), and [requirements.txt](../requirements/requirements.txt). The validated installed versions are recorded separately in [final-environment.txt](final-environment.txt).

## Evaluation, limitations, and migration

The [frozen V11 report](../runs/etf_v11/independent/research-results.md) contains the cohort inventory, eligibility audit, all seeds and costs, 12 figures, allocation and attribution diagnostics. Research reports use the prespecified cohort means. Paired uncertainty resamples 20-session circular blocks with synchronized dates across strategies and seeds. TQC's 2026 lead is an observed result over one market history, and the model recommendation is a post-test choice. The reserve is consumed and is not opened by the dashboard; replay reads the saved, digest-verified simulated ledgers.

F1–F2 added an application package and isolated runtime directory, extended the existing Streamlit terminal and launcher, and preserved the original data, financial execution, model archives, V11 reports and research code. See the [migration manifest](final-migration.json). The earlier [repository migration](repository_migration.md) documents archived Bitcoin paths and links; those paths were retained.

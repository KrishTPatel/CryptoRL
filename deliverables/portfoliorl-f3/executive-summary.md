# PortfolioRL executive summary

**Autonomous ETF portfolio management using deep reinforcement learning**

PortfolioRL is an experimental paper-trading system that allocates among four ETFs and cash. It uses completed daily data and current holdings to request the next move. The simulator executes any request at the next eligible exchange open with explicit fees and slippage. The agent can choose to Hold without a mandatory waiting period.

**Engineering outcome.** Eleven versions investigated observation features, reward design, model architecture, replay-based algorithms, forecasting and ensembles. The audited registered ETF program includes 606 new training trajectories and 64,492,032 training decisions. The selected V8 TQC cohort uses three fixed seeds, 50 observations, twin quantile critics and a 100,000-transition replay buffer.

### Locked 2026 evaluation · 229 XNYS sessions

| Cohort or benchmark | Net return | Sharpe | Max drawdown | Double cost |
| --- | --- | --- | --- | --- |
| V1-frozen | 2.51% | 0.265 | 14.97% | 2.36% |
| PPO250 | 6.03% | 0.457 | 13.21% | 5.51% |
| TQC100 | 9.33% | 0.670 | 11.73% | 8.31% |
| SPY buy and hold | 7.67% | 0.603 | 11.46% | 7.61% |

TQC passed all nine frozen challenger gates. The 95% paired interval for its Sharpe advantage over PPO250 was **−0.359 to +0.776**; the SPY interval also included zero. Three seeds used the same market period. Operational feature lookback overlapped the reserve, and the audit found no documented reserve-outcome optimization. The TQC recommendation is a post-test choice. Durable market outperformance remains unestablished.

### Demonstrate the application

From the repository root, run `python scripts/run_app.py --offline` in the project environment and open localhost:8518. Use the recorded V11 prices, equity and trade markers to demonstrate the system without a market feed. The normal launcher opens separate $10,000 TQC paper sessions with delayed monitoring and a daily decision cadence. First decisions were queued during closed-market tests; live-session fill settlement remains unverified.

[Research report](research-report.md) · [Technical specification](technical-specification.md) · [Repository README](../../README.md)

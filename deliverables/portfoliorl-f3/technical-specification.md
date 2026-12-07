# PortfolioRL technical specification

**Selected configuration:** V8 TQC100k, seeds 42, 123 and 456; 100,352 environment decisions per policy; 100,000-transition replay buffer.

| Component | Verified specification |
| --- | --- |
| Observation and action | 50 inputs: 4 × 10 standardized market features + 10 native portfolio fields; six bounded actor signals |
| Actor | 50 → 64 → 64, tanh, separate six-dimensional mean and log-standard-deviation heads; 8,204 parameters |
| Critics | Two 56 → 64 → 64 → 15 tanh quantile networks; 17,566 parameters together |
| Target copies | 17,566 copied weights; 30 pooled quantiles, drop upper four |
| Trainable parameters | 25,770 online network weights plus separately optimized log temperature |
| Optimization | Adam 0.0003, β=(0.9,0.999), ε=10⁻⁸; γ=0.995, Polyak τ=0.005 |
| Update schedule | Learning starts at 2,048 decisions; batch 128; one cycle per four decisions, 24,576 cycles; target update every cycle |
| Entropy | Automatic coefficient initialized at 0.1; target entropy −6 |
| Execution | SPY, QQQ, TLT, GLD and USD; $10,000; fractional long-only; prior close then next open; 2.5 bp fees + 2.5 bp slippage |
| Reward | 100 ln(E′/E) − 0.1152814100828903 × gross turnover; zero extra drawdown or relative-market penalty |
| Training data | Original ETF source window January 4, 2010–December 31, 2018 for the selected fold; training-only moments |
| Evaluation | January 2–November 30, 2026; 229 XNYS sessions; 48 registered paths including all three cost scenarios |
| Stack and hardware evidence | Python 3.14.7 / arm64 finalization host; CPU training recorded by V8; Stable-Baselines3 and sb3-contrib 2.9.2, NumPy/Pandas, PyTorch, Gymnasium, exchange-calendars, Streamlit and Plotly. Exact training CPU SKU is unrecorded. |

**Action.** Simplex projection produces target weights from the first five outputs. Intensity is the positive part of the sixth; zero is exact Hold. The deterministic policy uses the tanh-squashed actor mean. Only the actor is required for inference.

**Result.** Mean final equity $10,932.89, 9.33% net, 0.670 Sharpe, 11.73% maximum drawdown and 8.31% net at double costs. The result and recommendation use cohort means. The 95% paired Sharpe interval versus PPO250 includes zero.

The [locked protocol and inventory](../../runs/etf_v11/independent/frozen-protocol.json) contain every checkpoint and normalizer hash. [Reproduction scripts](README.md) regenerate reports and figures from saved artifacts without reopening the consumed reserve.

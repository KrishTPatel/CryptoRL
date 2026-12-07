# PortfolioRL research progression

Development comparisons and held-out outcomes are identified in each version.

### V1 · Original PPO baseline
**Question and hypothesis.** Could a cost-aware continuous policy make useful, infrequent ETF adjustments? PPO used target allocation and intensity over the four ETFs and cash. Reward variants and seeds were compared during development, then the frozen B cohort entered the original 2022–2025 holdout. The registered frozen cohort averaged 51.70% net, 50.49% at double costs and 0.782 Sharpe. Monthly momentum was stronger on that holdout. **Decision:** retain the frozen PPO baseline and its reproducible ledger, with evidence of viable simulated mechanics and no established superiority.

### V2 · Observation optimization
**Question and hypothesis.** Would richer momentum, relative strength, regime or portfolio inputs help a matched PPO agent? Expanded observation groups competed against the original observation at the same budgets, folds and seeds. At 50,176 decisions, momentum group M reached 0.724 Sharpe against 0.694 for Control. The All group raised net return to 33.50% versus 25.99%, with lower Sharpe of 0.599. **Decision:** no promotion. Added context and realized return gains did not consistently improve risk-adjusted outcomes.

### V3 · Reward optimization
**Question and hypothesis.** Could additional penalties improve economic behavior beyond a simple turnover coefficient? The search compared downside, variance and other growth-sensitive variants on matched chronological slices and replayed three cost scenarios. An early seed-42 combination reached 1.066 Sharpe at 25k and fell to 0.455 at 50k. The V0.5+L1 finalist achieved 7.69% drawdown against 13.60% for Control while holding 62.44% cash versus 32.92%. **Decision:** no promotion; retain the turnover reward. Suppressing volatility through cash exposure can fail the broader performance requirements.

### V4 · PPO hyperparameter optimization
**Question and hypothesis.** Could a better optimization schedule improve generalization at matched interaction counts? The study varied rates, discount/GAE behavior, epochs and other training settings across the existing folds, and ran uninterrupted and resumed controls. The E-epochs-20 challenger averaged 0.899 versus 0.694 at 100,352 decisions, with fold gaps −0.039, +0.842 and −0.190. PPO250k reached 0.924 across nine archived cells. **Decision:** no challenger promotion. The longer incumbent became the strongest overall development reference; mean uplift concentrated in one fold could not replace consistency.

### V5 · Action space and training duration
**Question and hypothesis.** Could a dedicated Hold gate or allocation-delta representation improve patience, and would longer training help the incumbent? The study compared incremental, gated, transfer and stick-breaking requests with matched controls and evaluated an exact continuation of PPO250k. PPO375k increased return to 45.93% from 41.98% but reduced Sharpe to 0.821 from 0.924 and worsened its weakest fold. **Decision:** retain PPO250k and the original action mapping. Extra interaction and an explicit gate were insufficient.

### V6 · Neural network architecture
**Question and hypothesis.** Could parameter sharing or recurrent memory improve learning from correlated ETFs? Compact feedforward, pooled/attention and recurrent policies were screened, with near-parameter-matched comparisons and exact recurrent resumption. Confirmed LSTM64 achieved 0.452 Sharpe versus 0.694 for Control, despite a slightly higher net return. **Decision:** no promotion. More capacity, recurrence and L2 regularization did not provide a durable development advantage.

### V7 · Training data diversity
**Question and hypothesis.** Would earlier actual ETF history, varied starting states or block-resampled paths improve robustness? V7 added 1,289 verified pre-2010 sessions, compared sampling and transfer strategies, and advanced a 60-session bootstrap using roughly half synthetic training. It reached 0.777 Sharpe at 100k versus 0.694 and a stronger worst fold, but returned 29.16% versus 34.18%. At 250k it fell to 0.791 versus 0.924. **Decision:** no promotion. Added unique dates and lower turnover were insufficient on the locked criteria.

### V8 · Alternative reinforcement learning algorithms
**Question and hypothesis.** Could off-policy critics and replay extract more from the same interaction budget? SAC, TD3 and TQC used the same observation, reward and settlement mechanics with their own verified training code. At 100,352 decisions, SAC reached 0.856 versus PPO's 0.694 but missed fold consistency. TQC with a 100,000-transition buffer reached 0.824 and cleared all nine matched-budget gates; at 250,880 it fell to 0.677. The TD3 screen had three cells, fewer than the confirmed nine-cell cohorts. **Decision:** promote TQC100k on matched development evidence while retaining PPO250k as the overall development reference.

### V9 · Hybrid predictive reinforcement learning
**Question and hypothesis.** Would a separate causal model supply useful risk context to the allocator? Purged chronological validation admitted only the probability of a 20-session loss above 5%. Adding four ETF probabilities to TQC gave 0.805 Sharpe versus 0.824 for standard TQC. A matched zero-input retrain reached 0.837. PPO with the same predictions reached 0.766 versus 0.694 at the shorter budget, below the required uplift. **Decision:** no promotion. Input-expansion controls and inference ablations did not establish forecast value.

### V10 · Ensemble optimization
**Question and hypothesis.** Could multiple independently trained seeds or algorithms reduce estimation noise? Eighteen configurations combined deterministic proposed weights or deltas through one ledger. The highest all-fold Sharpe was 0.900 for 25% PPO250k / 75% TQC100k, versus 0.924 for PPO250k. Its return was 44.09%, and double-cost return was 42.18%, yet it missed five promotion gates. **Decision:** no ensemble promoted, and adaptive weighting was not triggered. The added policy count and inference cost did not establish improved portfolio quality.

### V11 · Independent evaluation
**Question and hypothesis.** Would the locked TQC promotion survive comparison on a strategy-unscored calendar? The panel held the original frozen PPO cohort, PPO250k and TQC100k fixed, then replayed all three seeds and causal benchmarks in three cost scenarios. TQC's 9.33% mean net return and 0.670 Sharpe led the panel. It cleared all nine challenger gates against the longer PPO reference. **Decision:** select TQC for final research presentation as a disclosed post-test choice. The paired intervals do not establish statistical superiority.

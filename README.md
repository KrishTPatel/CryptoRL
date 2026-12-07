# PortfolioRL

PortfolioRL is an experimental reinforcement-learning system for daily ETF allocation and simulated paper execution. A policy allocates among **SPY, QQQ, TLT, GLD and USD cash** while managing transaction costs and existing holdings. The portfolio is long-only, with no leverage, borrowing or short selling. The application has no brokerage connection.

The final project uses the three locked **V8 Truncated Quantile Critics (TQC)** checkpoints at 100,352 decisions. Each seed has an independent paper account. The original frozen PPO accounts remain accessible with their histories intact.

![PortfolioRL overview with a new TQC paper account](docs/screenshots/final/01-overview.png)

## Run the terminal

Use the existing virtual environment from the repository root. The local artifact bundle must include the V11 protocol and replays, the archived TQC checkpoints and the registered normalizers. The launcher verifies the locked cohort before starting the default engine.

```bash
source .venv/bin/activate
python -m pip install -r requirements/requirements-etf.txt
python scripts/run_app.py
```

Open [localhost:8518](http://127.0.0.1:8518). The default engine advances the TQC accounts only. The terminal can also read the original PPO balances and histories. Press Ctrl+C to stop the launcher and both child processes. Logs are under `runs/etf_final/logs/`.

On the paper trading overview, use **Paper account** to choose a seed, and **Asset**, **Interval**, **Range** and **Chart type** to configure the chart. The order status shows whether the policy queued a Hold or a rebalance. Simulated fills appear after the daily bar is verified, starting 45 minutes after the session closes.

```bash
python scripts/run_app.py --offline
python -m unittest discover -s tests -q
```

Offline mode starts only Streamlit and reads the verified V11 archive. Choose a cohort or benchmark, seed, transaction-cost scenario and ETF. Use **Play**, **Pause**, **Reset**, or the date slider. At two sessions per second, all 229 sessions take about two minutes. Leave the historical workspace to view the live paper accounts in the normal launch.

## How the system works

```mermaid
flowchart LR
    Q[Delayed ETF quotes] --> T[Streamlit monitoring]
    B[Completed daily bars] --> V[XNYS and data validation]
    V --> F[Frozen normalization]
    F --> P[TQC actor]
    S[Actual paper portfolio] --> P
    P --> O[Queued decision for next XNYS open]
    O --> L[Isolated persistent paper ledger]
    L --> T
    E[Digest-verified V11 replays] --> H[Offline research playback]
```

Reinforcement learning was used because portfolio actions alter future holdings, trading costs and subsequent observations. The action is an allocation and rebalance request, so predicting a market move alone does not specify the trade. The policy sees 40 market inputs and 10 portfolio inputs. The actor uses two 64-unit tanh layers and emits six squashed deterministic signals at inference. Five signals project to a valid ETF-and-cash allocation. The sixth sets intensity, with zero preserving the holdings exactly.

The reward is 100 times the log equity change minus 0.1152814100828903 times gross executed turnover. Equity includes execution costs. Standard costs are 2.5 basis points each for fees and adverse slippage. TQC uses two distributional critics and discards the highest four of 30 target quantiles. The policy processes one completed daily session. Delayed Yahoo quotes can refresh throughout the day for monitoring; orders use a separately verified daily feed.

## Final evaluation

V11 evaluated the fixed seeds 42, 123 and 456 from **January 2 to November 30, 2026**, across 229 XNYS sessions. Each policy started with $10,000. Values below are means across frozen cohort seeds; SPY is one benchmark path.

| Cohort or benchmark | Ending equity | Net return | Sharpe | Maximum drawdown | Double-cost return |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original frozen V1 PPO | $10,251.32 | 2.51% | 0.265 | 14.97% | 2.36% |
| PPO250k | $10,602.86 | 6.03% | 0.457 | 13.21% | 5.51% |
| TQC100k | $10,932.89 | 9.33% | 0.670 | 11.73% | 8.31% |
| SPY buy and hold | $10,766.58 | 7.67% | 0.603 | 11.46% | 7.61% |

TQC passed all nine frozen challenger gates. The project selected it **after comparing the locked V11 panel**. The paired 95% block-bootstrap interval for its Sharpe difference over PPO250k was **−0.359 to +0.776**. The interval against SPY also spans zero. V11 covers less than one year, and the same market dates were shared by every seed. Prior paper warm-up overlapped the reserve window. The audit found no documented use of reserve outcomes for model optimization. These results do not establish durable market outperformance.

The separate 2022–2025 V1 holdout reported **51.70%** net return and **0.782** Sharpe for the original frozen PPO cohort. Those figures belong to the earlier PPO evaluation. The consumed 2026 reserve is retained for reproducibility and is excluded from further training or model selection.

## Research progression

| Phase | Question and outcome |
| --- | --- |
| V1 | Established PPO and froze the original paper cohort. |
| V2–V4 | Observation, reward and PPO hyperparameter experiments produced no promotion. |
| V5 | Tested allocation action variants and established 250,880 as the preferred PPO budget. |
| V6 | Compared neural architectures and recurrent memory; no challenger qualified. |
| V7 | Tested longer training histories, domain randomization and block resampling. |
| V8 | Compared SAC, TD3 and TQC; TQC cleared the matched-budget promotion gates. |
| V9 | Added causal predictive signals; no hybrid qualified. |
| V10 | Tested seed and cross-algorithm ensembles; none cleared the PPO250k gates. |
| V11 | Evaluated the locked panel once. TQC led the observed results and cleared all nine gates. |

Any future evaluation of the post-test selection needs a new prospective period. Provider delays, liquidity assumptions, fractional adjusted-share accounting, and the single evaluation path limit financial interpretation.

## Repository and reproducibility

| Path | Purpose |
| --- | --- |
| `portfoliorl/application/` | Final cohort registry, isolated paper accounts and read-only replay index |
| `cryptorl/etf/`, `old_versions/bitcoin/shared/feature_processor.py` | Preserved ETF data, features, execution and legacy account code |
| `dashboard/terminal.py`, `dashboard/final_replay.py` | Streamlit terminal and offline V11 playback |
| `portfoliorl/v2/`–`v11/` | Historical research and evaluation code |
| `runs/etf_final/` | Local TQC account state, monitoring cache and launch logs |
| `runs/etf_v8/development/` | Locked TQC checkpoints in their original locations |
| `runs/etf_v11/independent/` | Frozen protocol, evaluation replays, analyses and figures |
| `tests/`, `scripts/`, `docs/` | Verification, launcher and technical documentation |
| `old_versions/bitcoin/` | Archived Bitcoin research with compatibility paths |

The offline demo uses all 48 recorded V11 replays and does not run the one-time reserve evaluation again. The locked protocol SHA-256 is `e103fe97ce90be412e2ed82b35e94f463a898b868e4d95b85cc74b230e60e052`.

[Final technical guide](docs/final-portfoliorl.md) · [F1–F2 migration manifest](docs/final-migration.json) · [Screenshot gallery](docs/screenshots/final/README.md) · [Historical technical report](docs/portfoliorl.md) · [Earlier repository migration](docs/repository_migration.md)

## Archived Bitcoin research

CryptoRL is a local Bitcoin reinforcement-learning research project and live
paper-trading terminal. It runs six frozen policies in independent simulated
accounts against public Kraken BTC/USD data. The dashboard connects policy
decisions and simulated fills to portfolio equity and earlier research results.

PPO V4 is the primary candidate and recurrent PPO R2 is the registered
comparator. Each has frozen checkpoints for seeds 42, 123, and 456. Earlier
experiments progressed from incremental PPO actions through target allocation,
reward design, walk-forward cadence selection, multi-timeframe features, and
recurrent policies. V4 returned +2.74% in development and −1.18% in original
validation. R2 returned +3.88% and −1.75%, respectively. Reliable profitability
has not been established.

### Archived Bitcoin terminal

From the repository root, use the existing virtual environment.

```bash
source .venv/bin/activate
python -m pip install -r requirements/requirements-terminal.txt
python scripts/run_app.py --bitcoin-archive --all-models
```

Open [the local terminal](http://127.0.0.1:8501). The launcher verifies the
registered artifacts, starts both processes, and creates a session with all six
models if a session is not already active. Stop it with Ctrl+C. To change the
active model lineup, end the current session in Settings and create another.
Running the launcher again restores the saved session.

```bash
# Run the engine and dashboard independently, in separate terminals.
python -m cryptorl.paper_trading --all-models
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.headless true

# Watch logs from the unified launcher.
tail -f runs/paper_trading/engine.log runs/paper_trading/dashboard.log

# Export a session using its ID from Settings.
python -m cryptorl.paper_trading --export-session SESSION_ID --output runs/paper_trading/exports/SESSION_ID

# Run offline tests.
python -m unittest discover -s tests -v
```

## Architecture

```text
Kraken public ticker and hourly candles
  -> standalone paper engine
  -> completed candle features + frozen normalizer + per-policy state
  -> scheduled decisions -> fresh-quote simulated fills and portfolio marks
  -> SQLite decision, execution, session and equity history
  -> local Streamlit dashboard and CSV/JSON exports
```

| Location | Contents |
| --- | --- |
| `cryptorl/` | Kraken adapter, model loading, portfolio accounting, SQLite, engine and CLI |
| `dashboard/` | Streamlit terminal, read services, and legacy research interface |
| `scripts/run_app.py` | Local process launcher |
| `old_versions/bitcoin/phase11/implementation/`, `models/phase11/` | Registration, protocol validation, frozen artifacts and reports |
| `old_versions/bitcoin/V1…V7/` and `shared/`, `models/ppo_v*/` | Historical pipelines, environments, training and saved experiments |
| `tests/`, `docs/` | Automated tests, data manifests, terminal operations and migration |
| `runs/paper_trading/` | Local SQLite database, logs and exports |

## Dashboard and replay

Live Trading shows price, session, clock and recent trades. Model Decisions
exposes the last actor distribution, inputs and decision history. Portfolio
Comparison and Trade History use persisted account records. Historical Replay
uses saved development trajectories with playback controls and optional
reconstructed recurrent state. Research Overview, Training Monitor, Model
Architecture, System Status and Settings cover research outputs, run telemetry,
model structure, engine health and session controls.

The [terminal guide](docs/paper_terminal.md) defines the pages, metrics, session
controls, database and fill assumptions. The
[migration report](docs/repository_migration.md) records the audit and file
changes.

![Live Trading dashboard during the Kraken connectivity check](docs/paper-terminal-live.png)

## Research commands

```bash
# PPO V1 example. Use a new run directory for new research.
python -m old_versions.bitcoin.V1.train_ppo --run-dir models/ppo_v1/example --timesteps 10000 --seed 42
python -m old_versions.bitcoin.V1.evaluate_ppo --run-dir models/ppo_v1/example --checkpoint best.zip

# Rebuild the Phase 11 research summary from saved results.
python -m old_versions.bitcoin.phase11.implementation.research

# Original research dashboard and desktop Kraken chart.
python -m streamlit run dashboard/legacy_research.py --server.address 127.0.0.1
python -m old_versions.bitcoin.shared.trading_env
```

See [research history](old_versions/bitcoin/shared/RESEARCH_HISTORY.md) for historical data acquisition,
feature definitions, model progression, and versioned experiment commands.
The [PPO V7 research report](docs/ppo_v7.md) covers the independent five-minute
pilot, reward calibration and historical replay.
The live engine has no training path or reserved-dataset reader. Startup checks
the frozen Phase 11 protocol, checkpoint hashes and normalizer hashes.

## Data and simulation limits

Historical data comes from Kraken’s hourly BTC/USD OHLCVT archive. The paper
terminal uses public Kraken spot ticker and completed hourly OHLC data. The
live REST window is limited to roughly 720 hours; gaps block inference until the
required contiguous warm-up is available. Live fills use the first eligible
fresh quote after inference with registered simulated fees and adverse
slippage. Historical replay uses its registered candle-based fill assumptions.
Both are simulations, and ticker marks do not model order-book depth, liquidity,
or market impact. [Kraken archive documentation](https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data)

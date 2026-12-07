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

## Historical BTC/USD candles

The historical pipeline uses Kraken spot BTC/USD data. Start with the [official
OHLCVT archive](https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data).
Kraken publishes the full archive as several large parts. Follow its instructions
to verify and join them, then pass the assembled ZIP or extract just
`XBTUSD_60.csv` and pass that file. The importer reads only the hourly BTC/USD
member. The same `--archive` option accepts quarterly ZIPs. Repeat the flag to
import multiple archives together.

```bash
# Import the archive and export a reproducible four-year window.
python historical_data.py --archive /path/to/XBTUSD_60.csv \
  --start 2022-10-01 --end 2026-10-01 \
  --output data/kraken_btc_usd_1h/2022-10-to-2026-10.csv

# Merge recent completed candles into the existing cache.
python historical_data.py --update

# Report from the cache offline.
python historical_data.py --start 2022-10-01 --end 2026-10-01

# Run the automated tests without network access.
python -m unittest discover -s tests -v
```

The date range selects the report and optional export. It defaults to four years
ending at the start of the current UTC hour. The start is inclusive and the end
is exclusive. The cache retains imported rows outside that range for later
queries. Its default directory, `data/kraken_btc_usd_1h/`, contains
`candles.csv` and the latest run's `summary.json`. Pass `--cache-dir` to use a
different location.

Each row contains the candle's UTC opening timestamp, OHLC prices in USD, volume
in BTC, trade count, and source (`archive` or `rest`). The pipeline validates
hour alignment and OHLC bounds, sorts by timestamp, excludes incomplete candles,
and collapses identical duplicates. Conflicting records within one input group
fail validation. A newly imported archive can replace a cached value at the same
hour. REST fills uncached hours. Gaps are reported with their start, exclusive
end, and length. Every output candle comes from Kraken.

The [Kraken REST OHLC endpoint](https://docs.kraken.com/api-reference/market-data/get-ohlc-data)
serves roughly 30 days of hourly candles. Run `--update` regularly to keep the
cache current and import new quarterly archives to recover older gaps. The
pipeline drops the REST response's uncommitted last row and excludes any candles
at or after the current UTC hour. Kraken's archive covers one exchange and
includes only intervals with trades. A missing hour in the combined report may
also reflect an unavailable source period. Use the gap report before treating
adjacent rows as consecutive hours.

For Python callers, `historical_data.refresh(...)` returns a pandas DataFrame
and the summary dictionary. The DataFrame includes the `close` column accepted
by `CryptoTradingEnv`. The live chart uses its original market-data path.

### Verified dataset

The documented four-year archive window contained **35,043 of 35,064 hours**
(99.94% coverage), leaving **21 missing hours**. A live REST refresh added 720
completed candles. The [dataset summary report](docs/historical-data-summary.json)
records that run through November 30, 2026, including the 739-hour gap between
the end of the archive and the oldest candle returned by REST.

### Data terms

Kraken publishes the data for download. The archive page does not list an
open-data license. Keep raw files and cached candles local, and check the
[applicable Kraken terms](https://www.kraken.com/legal) before redistribution,
public display, or commercial use. Market data files under `data/` are ignored
by Git. The repository includes the pipeline, tests, and aggregate report.

## Chronological train, validation, and test splits

Run `python dataset_split.py` from the project root to split the fixed
`2022-10-to-2026-10.csv` export. The command creates `train.csv`,
`validation.csv`, `test.csv`, and `manifest.json` under
`data/kraken_btc_usd_1h/splits/`. Use `--source` and `--output` for a different
snapshot and destination. Rebuilding the same split reproduces the files.
An existing split for a different snapshot requires a new output directory.

The cuts are at the floored 70% and 85% positions among observed candles.
Boundaries are UTC, with inclusive starts and exclusive ends. The
[split manifest](docs/dataset-split-manifest.json) records the exact boundaries,
row and missing-hour counts, and SHA-256 checksums for the source and each split.

Training code should call `dataset_split.load_training_data()` for two separate
DataFrames. Fit transformations and model parameters on the training frame,
then apply the frozen transformations to validation for model selection. Build
causal features and keep each episode's transitions inside its own partition.
The training loader works with only the manifest, `train.csv`, and
`validation.csv`. Reserve `test.csv` for final evaluation after freezing the
model and preprocessing configuration.

## Market features

Fit the feature normalizer from the verified training split:

```bash
python feature_processor.py --lookback 24
```

This writes `data/kraken_btc_usd_1h/feature-normalization.json`. The JSON stores
the feature order, training means and scales, fit coverage, and observation
lookback. Keep it with the model checkpoint for inference. The fitting command
opens only `train.csv` and the split manifest.

```python
from dataset_split import load_training_data
from feature_processor import DEFAULT_PARAMETERS, FeatureProcessor
from historical_data import fetch_recent

processor = FeatureProcessor.load(DEFAULT_PARAMETERS)
train, validation = load_training_data()
train_times, train_windows = processor.observations(train)
validation_times, validation_windows = processor.observations(validation)

# Kraken REST hourly OHLC is separate from the live trade chart.
available_at, live_window = processor.latest(fetch_recent())
```

The processor accepts chronological hourly candle opens, close prices, and BTC
volume. Each feature row is timestamped at the candle's **close**, when its
inputs are available. Passing `as_of` restricts inputs to candles closed by that
time. Live inference applies that cutoff automatically and rejects stale or
insufficient history.

The 11 features are one-hour simple return, 20-hour SMA and EMA relative to the
close, 14-hour RSI on a 0–1 scale, MACD (12/26/9) line, signal, and histogram
relative to the close, both 20-hour Bollinger Bands (two population standard
deviations) relative to the close, 24-hour standard deviation of hourly
returns, and current volume divided by the preceding 24 hours' mean volume.
RSI uses rolling simple averages and maps flat prices to 0.5. EMA weights are
truncated to five spans so a finite live history can reproduce the historical
calculation. A default window has shape `(24, 11)` and needs at least 197
consecutive usable candles, including indicator warm-up. Missing hours and
invalid price or volume values restart warm-up. Undefined feature rows, such
as relative volume with a zero denominator, are excluded from observations.

Indicators use only inputs available by each candle close. Normalization is a
separate fit over the training feature rows. Historical and live transforms
then use those frozen statistics. For a walk-forward experiment, fit a new
normalizer using only the training portion of each fold.

## PPO V1 trading environment

`trading_env_v1.CryptoTradingEnvV1` is the hourly spot simulator for PPO
`MlpPolicy`. The original `CryptoTradingEnv` and live chart command
`python trading_env.py` retain their original behavior.

```python
from random_agent import run_random_episode
from trading_env_v1 import CryptoTradingEnvV1

train = CryptoTradingEnvV1.from_split("train")
validation = CryptoTradingEnvV1.from_split("validation")
initial, steps = run_random_episode(validation, seed=42)
fills = validation.trade_log
```

The factory loads the saved training normalizer. Training opens only the
training partition. Validation uses the verified validation partition.
The earliest eligible validation start is independent of the seed. Use
`reset(options={"start_time": "<UTC candle close>"})` for another eligible start.
Training draws a start uniformly from eligible positions using Gymnasium's
seeded generator. Both modes require a contiguous, fully warmed run with
enough bars for all 1,440 steps by default. Set `episode_steps` for shorter
or longer runs. The final observation of a contiguous data segment is a
terminal replay state. If the configured time limit arrives while more
contiguous data remains, the episode is truncated. No episode carries a
position across a gap or split, and final equity is marked without forced
liquidation.

### Observation and actions

The observation is a flat `float32` Box of shape `(269,)` with the default
24-hour feature lookback. The first 264 values are the frozen-normalized
market features, oldest candle first, with columns in the saved `FEATURES`
order within each candle. Their bounds are ± the maximum finite float32
value. The remaining five values, in order, are cash allocation `[0, 1]`,
BTC allocation `[0, 1]`, cumulative equity return `[-1, float32 max]`,
current drawdown `[0, 1]`, and the previous action ID `[0, 2]`. Reset uses
Hold as the previous action. The optional feature-processor lookback changes
the shape to `(lookback × 11 + 5,)`.

The action space is `Discrete(3)`. **0** holds, **1** uses 25% of cash to
buy BTC, and **2** sells 25% of held BTC. `transaction_fraction` can be set in
`(0, 1]`. A buy with zero cash or a sell with zero BTC produces no fill.
The random baseline samples action IDs from the selected environment's
space and works with both environment versions.

### Timing, accounting, and reward

1. At the close of hour *t*, expose only completed features and mark any
   existing position at that close.
2. Fill the action at hour *t+1*'s open with adverse slippage, 0.05% by
   default. The next open is an OHLCV execution proxy at the hour boundary.
   A buy's budget includes the fee, so buy quantity is budget divided by
   `(1 + fee) × execution_price`. A sell credits quantity times execution
   price less its fee. The default fee is 0.1% of executed notional.
3. At hour *t+1*'s close, compute equity as USD cash plus BTC times that
   close. Update the peak, current drawdown, and maximum drawdown at those
   close marks. Reward is `100 × ln(new equity / previous equity)`.
   Fee and slippage costs are already reflected in cash or BTC. The reward
   has no additional cost or drawdown adjustment.

Each reset starts with $10,000 cash and zero BTC by default. Executed fills
record open and close timestamps, fill and reference prices, BTC quantity,
USD fee and slippage cost, resulting balances, equity at the reference
open, and close-marked portfolio metrics. The simulator assumes immediate
full fills, fractional BTC, and a fixed fee and slippage rate. It models
neither market depth nor intrabar drawdowns.

Install the PPO environment checker with
`python -m pip install -r requirements-ppo.txt`, then run
`python -m unittest discover -s tests -v`.

## PPO V1 training and validation

```bash
python -m pip install -r requirements-ppo.txt
python train_ppo.py --run-dir models/ppo_v1/smoke-10000-seed42 --timesteps 10000 --seed 42
python evaluate_ppo.py --run-dir models/ppo_v1/smoke-10000-seed42 --checkpoint best.zip
tensorboard --logdir models/ppo_v1/smoke-10000-seed42/logs
```

Use a new run directory for each training attempt. The default CPU policy has
separate 64-by-64 Tanh actor and critic networks. Pass `--config PATH` with
JSON overrides for any `PPOConfig` field. Timesteps are a lower bound
because PPO collects whole rollouts. With the default 2,048-step rollout,
a 10,000-step request collects 10,240 environment steps.

The run directory stores the frozen normalizer, data fingerprints and split
boundaries, configuration, versions, checkpoints, and training logs.
`best.zip` is selected by the highest mean net validation episode return
across the deterministic validation windows. Exact ties retain the earlier
checkpoint. Each validation uses a separate environment and a policy with
copied weights. Checkpointing and validation run after PPO updates, including
at the final update. `final.zip` contains the last trained weights. Load
either ZIP for inference with `stable_baselines3.PPO.load(path, device="cpu")`
and use the accompanying frozen normalizer to build observations.

Evaluation writes per-episode and aggregate metrics plus six PNG charts
under the run's `evaluation/<checkpoint>` directory. It uses the earliest
eligible validation start and then the earliest remaining full episode
whose candle history, including warm-up, is disjoint. Strategies start
with the same cash and use the same execution times, fees, and slippage.
The buy-and-hold benchmark makes a single full-cash purchase. PPO and the
random policy use the standard 25% transaction fraction. Final BTC is
valued at the last close. The initial smoke test exercises the training and
evaluation paths on historical data. Validation was used to select the
checkpoint, so its performance is selection-biased.

## Phase 5 controlled PPO experiments

```bash
python run_ppo_experiments.py --jobs 3
python analyze_ppo_experiments.py
```

The runner trains independent CPU seeds 42, 123 and 456 with constant PPO V1
hyperparameters. It records checkpoints at the first full rollout at or beyond
100,000, 250,000 and 500,000 steps. Add `--resume` to the runner to pick up from
the latest complete recovery checkpoint. Resume restores the optimizer, random
generators, and in-progress training episode, and writes a separate log segment.
Completed runs are reused. Use `--root` with both commands for a separate suite.
Checkpoint continuation uses serialized local state, so load only files you trust.

Checkpoint selection uses mean net return across the four fixed 720-hour
validation episodes. The report also evaluates 360- and 1,440-hour episodes
separately, with overlap documented. The analysis directory contains the
Markdown report, JSON summary, and nine charts. Recovery checkpoints are
evaluated on the 720-hour windows. Milestones and each seed's selected checkpoint
also get all episode lengths and zero- and double-cost sensitivity runs.
The smoke experiment is read for comparison and retained in its original directory.

## PPO V2 target allocation experiments

```bash
python run_ppo_v2.py --smoke-only
python run_ppo_v2.py --jobs 3
python evaluate_ppo_v2.py
```

The runner gates the nine independent 100,000-step experiments on the
10,000-step smoke test. Use `--resume` to continue interrupted runs.
Use `--root` for a separate suite. V2 artifacts are stored under
`models/ppo_v2/phase6/`. Evaluation uses only validation data and the
saved Phase 5 comparison results.

Action IDs 0 through 10 request BTC exposure from 0% through 100% in 10-point
increments. The last observation value is the previous requested fraction
in `[0, 1]`, with zero at reset. The market window and other portfolio fields
retain their order and dtype. V1 and V2 checkpoints have different Gymnasium
schemas. For standalone V2 inference on prepared observations, use
`evaluate_ppo_v2.load_v2(path)`.

Exposure is measured at the next open. Orders target the post-cost exposure
at that reference price, then equity is marked at the next close. A target
within `1e-12` of the reference exposure is already satisfied. Otherwise the
engine skips a deviation strictly below the threshold, treating values within
`1e-12` of the threshold as equality. Equality permits execution. The same
rule applies to 0% and 100% requests. A skip still records the requested target
in the observation for the next decision. Reward remains net log equity return.

## PPO V3 reward engineering

```bash
python run_ppo_v3.py --smoke-only
python run_ppo_v3.py --jobs 3
python evaluate_ppo_v3.py
```

The runner checks both environment schemas and gates the seven three-seed
configurations on the TD1 smoke test. It retrains the zero-penalty control
with the same telemetry as the shaped runs. Use `--resume` to continue from a
checkpoint, and `--root` on both scripts for a separate suite. By default, V3
writes under `models/ppo_v3/phase7/`. The evaluator can run alongside training
with `--wait`.

The hourly reward is 100 times the log equity ratio, minus the turnover
coefficient times executed notional divided by pre-trade opening equity,
minus the drawdown coefficient times the positive increase in drawdown.
Turnover and drawdown use fractions. Fees and slippage enter actual equity
once. A 10% turn at a coefficient of 0.50 or a one-point drawdown increase
at a coefficient of 5 each subtracts 0.05 reward units.

Gzipped training-step diagnostics are stored with the PPO logs. Evaluation
exports episode aggregates, reward-scale diagnostics, actual financial
metrics, a Markdown report, and charts. Best checkpoints are chosen by
actual mean net return on the same four 720-hour validation episodes as
Phases 5 and 6. Sensitivity replays use frozen weights at zero and double costs.

## PPO V4 walk-forward and cadence research

```bash
python run_ppo_v4.py --smoke-only
python run_ppo_v4.py --jobs 6
python evaluate_ppo_v4.py --jobs 4
```

Use `--resume` after an interrupted run and `--root` for a new suite. V4 keeps
V1's observation and incremental actions, and uses three expanding folds
built exclusively from the original training partition. Each fold has its
own training-fitted normalizer. Evaluation warms indicators inside the
assigned evaluation partition. The original validation comparison runs
after the development selections are fixed.

A Gymnasium step advances up to 1, 4, 12 or 24 market hours with at most one
order, at the first open. The account is marked hourly. PPO gamma and GAE
lambda are their hourly values raised to the interval length. The decision
reward discounts each constituent hour by its offset within the interval.
Study episode lengths divide evenly by all four intervals. Short custom
episodes can have a partial final step, whose realized rewards use only
the hours that occurred. Training corrects time-limit bootstrapping to use
the actual number of elapsed hours in that final step.

The pipeline records policy decisions and market hours separately. The
100,000-hour budget is rounded up by rollout size. The protocol selects by
equal-weighted development net return across seed-fold cells. Gamma and
entropy are screened sequentially with seed 42, then confirmed across three
seeds against the incumbent. Reports and charts go in the V4 run's
`analysis/` directory. Use `evaluate_ppo_v4.py --wait` to evaluate
completed jobs alongside the remaining training.

## PPO V5 multi-timeframe ablation

```bash
python run_ppo_v5.py --prepare-only
python run_ppo_v5.py --smoke-only
python run_ppo_v5.py --jobs 6
python evaluate_ppo_v5.py --jobs 4
```

Use a fresh `--root` for a separate run, or `--resume` to continue an existing
suite. The default artifact directory is `models/ppo_v5/phase9/`.
Feasibility rejects incomplete UTC buckets, records the blocked full
higher-timeframe schema, and keeps all ten registered Phase 8 evaluation
windows using compact higher-timeframe features.

Control uses the original 24 × 11 hourly block. MT1 adds 24 × 5 four-hour
values. MT2 adds 5 × 5 daily values. MT3 adds both. The resulting dimensions
are 269, 389, 294, and 414. Each fold freezes training-only normalization
by timeframe. Completed candle windows align by close time with a strict
one-bucket freshness limit, and gaps restart indicator warm-up. For live
format use, pass ordered hourly OHLCV with UTC or epoch-second timestamps
to `MultiTimeframe.latest(frame, as_of=...)`. A live client needs historical
warm-up from its hourly cache. The desktop trade chart remains independent.

The V5 feature ablation holds the selected V4 policy and training settings
fixed. All models use the same eligible starts and evaluation schedule per
partition. Configuration selection uses mean final net return on the nine
development seed–fold cells. Original validation is secondary.

## PPO V6 recurrent architecture comparison

```bash
python -m pip install -r requirements-recurrent.txt
python run_ppo_v6.py --smoke-only
python run_ppo_v6.py --jobs 6
python evaluate_ppo_v6.py --jobs 5
```

Use a fresh `--root` for a separate experiment or `--resume` to recover an
interrupted one. SB3-Contrib 2.9.2 matches the existing Stable-Baselines3
pin. The research runner preserves V4's full hourly observations, 12-hour
decision clock, reward and fold-specific normalizers.

R1 and R2 use separate one-layer actor and critic LSTMs with hidden sizes
32 and 64, followed by separate 64 × 64 Tanh MLPs. State masks apply at
episode boundaries. Recurrent optimizer minibatches retain contiguous
sequence pieces and mask padding. For inference, use
`run_ppo_v6.load_model(directory, architecture)` and a new
`RecurrentInference(model)` per episode, then call `choose(obs, step)` on
each sequential decision. A backward seek requires replaying from the
episode start or restoring a verified state snapshot. Recovery checkpoints
add both branches' hidden and cell states to the existing optimizer,
portfolio, episode-mask, and RNG recovery state.

The locked three-fold score selects architecture using final mean net
return. Original validation and the additional 2024-11-01 to 2025-01-24
UTC fold are secondary. The additional fold was within wider historical
training ranges in earlier phases. The suite saves actual hourly equity,
portfolio state and fills in each run's `hourly_replays.jsonl.gz`, and
separate traditional benchmark traces by partition.

## Phase 11 research dashboard and frozen evaluation

The consolidated report, final checkpoints, and sealed evaluation protocol
are under `models/phase11/`. Final training combines the original train and
validation partitions, fits a new normalizer, and produces independent
fixed-budget final checkpoints for V4 and R2. The reserved partition was
left sealed. The audit is in `phase11/integrity_audit.md`.

```bash
python -m pip install -r requirements-dashboard.txt
python -m phase11.research
python -m streamlit run research_dashboard.py --server.address 127.0.0.1 --server.headless true
```

The local dashboard reads the consolidated report and Phase 10 hourly
replays. Use the elapsed-hour slider or playback toggle to inspect an
episode. The mean curve aligns independent episodes by elapsed duration.
Benchmark overlays require identical UTC timestamps.

The following command is for Phase 12, after separate explicit authorization.
It verifies the sealed protocol, all six model identities, and the dataset
manifest, then writes an exclusive first-access receipt before loading
reserved rows.

```bash
python -m phase11.final_evaluation --authorize-reserved-test
```

The sealed study does not accept new checkpoints or select a seed from
held-out performance. Reproduce final training in a different output
directory with `python -m phase11.prepare --root models/phase11-repeat`.

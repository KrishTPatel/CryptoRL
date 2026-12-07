# CryptoRL paper terminal operations

## Session and execution clock

Settings lets you pick frozen models and starting USD. Each selected model and
each benchmark gets its own cash and BTC ledger. The default is $10,000 each.
One session can run or pause at a time. Stop archives it, and the next session
starts with fresh portfolios. Pause cancels unfilled decisions and suppresses
execution. Scheduled observations and recurrent updates continue while paused.
Ctrl+C stops the processes. A restart reopens the saved database and restores
positions and recurrent state when the checkpoint and decision sequence match.

The engine uses 00:00 and 12:00 UTC boundaries. At each boundary it requires a
fresh ticker and 197 contiguous hourly candles ending at that boundary. It
waits up to ten minutes for inputs, then records a missed slot. Gaps and broken
continuity cause R2 to restart its hidden and cell state. Repeated refreshes
cannot generate orders. The engine is the only scheduler.

The newest completed candle closes exactly at the clock boundary. The 24 most
recent indicator rows map to 264 normalized float32 values followed by cash
allocation, BTC allocation, cumulative return, hourly drawdown and previous
action. The processor uses the registered frozen normalization and causal
indicators. The displayed live drawdown uses the live price peak, independent of
the completed-hour peak used by the policy.

The policy selects the most probable action. Action order is Hold, Buy, Sell.
Each Buy budgets 25% of available cash including commission, and each Sell
reduces BTC holdings by 25%. The clock slot, inference time and fill time are
separate. A simulated fill uses a fresh public ticker received after inference
when available within two minutes, subject to the ten-minute decision deadline.
A quote is fresh for up to 20 seconds. Unfilled decisions are retained with
their status. Kraken WebSocket is preferred, with public REST polling and
backoff on failure. The engine records receipt timestamps, exchange timestamps
when provided, latency, and bid/ask spread.

## Portfolio and policy metrics

| Metric | Interpretation |
| --- | --- |
| Action probabilities | Frozen actor probabilities for Hold, Buy and Sell. They sum to one and describe action preference for one observation. They are not probabilities of profitable trades. |
| Equity | Cash plus BTC quantity times the latest mark. If quotes go stale, the last stored mark remains visible with a stale feed warning. |
| Realized P/L | Net sale proceeds minus the weighted-average cost allocated to the sold quantity, including acquisition fees. |
| Unrealized P/L | Marked BTC value minus remaining cost basis. Realized plus unrealized P/L equals equity minus starting equity, subject to floating-point rounding. |
| Drawdown | Percentage decline from the prior equity peak, including the current mark. Maximum drawdown is the greatest recorded decline. |
| Turnover | Accumulated traded notional divided by pre-fill marked equity. Higher turnover generally incurs larger costs. |
| Exposure | BTC market value as a share of equity. Check exposure, costs and drawdown alongside return when comparing accounts. |

A Buy uses ticker × 1.0005 and a Sell uses ticker × 0.9995 under the registered
0.05% slippage. The registered fee is 0.1% of executed notional. Slippage
changes execution price once and is reported separately. Spread is informational.
For example, spending 25% of $10,000 at a $100,000 ticker reserves $2,500,
uses a $100,050 execution price, and buys about 0.02496254 BTC after a $2.4975
fee. Cash becomes $7,500 and equity at the reference mark is about $9,996.25.

Paper accounts cannot borrow, short or use exchange credentials. A Buy & hold
benchmark enters once at the first eligible slot. Fixed 25/50/75% portfolios
enter at their target, then consider rebalancing at UTC midnight if allocation
deviates by five percentage points. Cash stays in USD. Random selects a
deterministic seeded action at each slot. Active benchmarks share the same
quote eligibility and cost model. Fees, slippage and decision fraction follow
the validated registration.

## Dashboard

| Page | Data and controls |
| --- | --- |
| Live Trading | Kraken marks and completed candles, freshness, active portfolios, slot countdown and trade markers |
| Model Decisions | Checkpoint and seed, live and completed marks, actual action distribution, recurrent status, observation values and decision history |
| Portfolio Comparison | Equity, drawdown, current exposure, costs and return across portfolios and benchmarks |
| Trade History | Ledger of executed simulated trades with filters and CSV/JSON exports |
| Historical Replay | Archived Phase 10 trajectories, date and checkpoint selection, step and speed controls, benchmark overlays and recurrent verification |
| Research Overview | Prior model configurations, validation metrics, costs, and version progression |
| Training Monitor | Real saved run metadata and supported live heartbeat and SB3 telemetry |
| Model Architecture | Registered policy inputs, actor and critic layers, parameter counts and outputs |
| System Status | Latest heartbeat, feed source, latency, warm-up, verified models and errors |
| Settings | Create, pause, resume or archive sessions, set display refresh and find export command |

Replay uses development and original validation data only. Saved episode
results can use next-candle open fills, while live paper accounts use eligible
post-inference quotes. Separate histories and different market windows make
their returns unsuitable for direct comparison without controlling for those
differences. Earlier V1–V5 artifacts can be inspected through Research Overview
and the original phase commands. Full interactive replay depends on existing
Phase 10 trajectory archives.

## Storage and security

`runs/paper_trading/terminal.sqlite3` persists sessions and per-model portfolio
state, UTC hourly candles, normalized quote records, decisions, simulated
trades, account snapshots, audit events and engine status. Decision uniqueness
is per session, portfolio and UTC slot. At most one fill references each
decision. The storage writes fills, portfolio updates and audit events in one
transaction. Dashboard reads use read-only connections. Settings sends only
explicit session-control writes. The engine takes an advisory lock per database
to prevent two schedulers.

Use `CRYPTORL_PAPER_DB` to select a separate database for experimentation.
The launcher logs both child processes beside the database. Session exports
write CSV and JSON for session metadata, balances, decisions, fills, snapshots
and the audit trail. Runtime snapshots and quotes accumulate locally without
automatic retention. Charts sample long date ranges, and exports retain the
full recorded history. Preserve SQLite's WAL files with the database when taking
a live backup, or stop both processes before copying the database.

The launcher binds to localhost and the engine only calls public market data.
Do not expose the Streamlit service as a public multiuser service. The default
launcher uses Unix advisory locking. Hourly candles are sourced from Kraken's
limited public REST history. The display does not reconstruct intrahour OHLC
or model queue position, depth or market impact.

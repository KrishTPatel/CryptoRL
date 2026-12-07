"""CryptoRL local live and historical analytics terminal."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
from time import time
import sqlite3

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from cryptorl.market_data import HOUR
from cryptorl.paper_trading.engine import FRESH
from cryptorl.paths import MODELS, FROZEN, PAPER_DB
from cryptorl.storage import MODEL_KEYS, control_session, create_session, initialize
from dashboard.charts.terminal import BLUE, GREEN, ORANGE, RED, candles as terminal_candles, plot
from dashboard.services import frame, rows, state, time_label, training_catalog
from old_versions.bitcoin.phase11.implementation.dashboard_data import discover, elapsed_mean, replay_records
from old_versions.bitcoin.phase11.implementation.protocol import read

st.set_page_config(page_title="CryptoRL Terminal", page_icon="₿", layout="wide")
st.sidebar.title("₿ CryptoRL")
st.sidebar.markdown("**PAPER TRADING · USD**")
PAGES = ("Live Trading", "Model Decisions", "Portfolio Comparison", "Trade History", "Historical Replay",
         "Research Overview", "Training Monitor", "Model Architecture", "System Status", "Settings", "V7 Research")
page = st.sidebar.radio("Workspace", PAGES, label_visibility="collapsed")
st.sidebar.caption("Local simulation · UTC")
st.title(page)
st.caption("PAPER TRADING · Simulated balances and executions")
ACTION = {0: "Hold", 1: "Buy", 2: "Sell"}
RANGES = {"1 hour": 1, "6 hours": 6, "24 hours": 24, "7 days": 168, "30 days": 720, "Full session": None}


def session_pick(key):
    sessions = rows("SELECT * FROM sessions ORDER BY started DESC")
    return st.selectbox("Session", sessions, format_func=lambda s: f"{s['id'][:8]} · {s['state']} · {time_label(s['started'])}",
                        key=key) if sessions else None


def countdown(slot):
    if slot is None:
        return "—"
    seconds = max(0, int(slot - time()))
    return f"{seconds//3600:02}:{seconds%3600//60:02}:{seconds%60:02}" if seconds else "Due · awaiting data"


def tick_info():
    data = rows("SELECT data FROM status WHERE key='engine'")
    quote = rows("SELECT * FROM quotes ORDER BY observed DESC LIMIT 1")
    quote = quote[0] if quote else {}
    health = data[0] if data else {}
    active = time() - health.get("heartbeat", 0) < 20
    recent = active and health.get("fresh", False) and time() - quote.get("observed", 0) <= FRESH
    return quote, health, active, recent


@st.cache_data
def saved_replays(path, modified):
    return replay_records(path)


def archived(path):
    return saved_replays(path, path.stat().st_mtime_ns)


def get_series(sid, cutoff):
    bounds = rows("SELECT MAX(observed) AS end FROM snapshots WHERE session=?", (sid,))
    if not bounds or bounds[0]["end"] is None:
        return pd.DataFrame()
    interval = max(5, int((bounds[0]["end"] - cutoff) / 1440))
    return frame(rows("""
        SELECT s.* FROM snapshots s JOIN (
            SELECT model, MAX(observed) AS observed FROM snapshots
            WHERE session=? AND observed>=?
            GROUP BY model, CAST(observed / ? AS INTEGER)
        ) sample ON s.model=sample.model AND s.observed=sample.observed
        WHERE s.session=? ORDER BY s.observed
        """, (sid, cutoff, interval, sid)), "observed")


def get_log(table, sid, cutoff=0):
    field = "executed" if table == "trades" else "slot"
    return rows(f"SELECT * FROM {table} WHERE session=? AND {field}>=? ORDER BY {field} DESC", (sid, cutoff))


def candle_trace(candles):
    if candles.empty:
        return []
    return [terminal_candles(candles.set_index("utc"), "Completed hourly BTC/USD")]


def fills(fig, trades, name):
    for side, color, symbol in (("buy", GREEN, "triangle-up"), ("sell", RED, "triangle-down")):
        part = [r for r in trades if r["side"] == side]
        labels = [f"{side.title()} · {name}<br>{time_label(r.get('executed', r.get('execution_timestamp')))}<br>"
                  f"Price ${r['price']:,.2f}<br>{r['quantity']:.8f} BTC · ${r['notional']:,.2f}<br>"
                  f"Fee ${r['fee']:.2f} · Slippage ${r['slippage']:.2f}<br>BTC allocation {r.get('btc_allocation', 0):.1%}"
                  for r in part]
        stamp = [pd.to_datetime(r.get("executed", r.get("execution_timestamp")), unit="s", utc=True) for r in part]
        fig.add_scatter(x=stamp, y=[r["price"] for r in part], mode="markers", name=side.title(),
                        marker=dict(color=color, symbol=symbol, size=11), text=labels, hoverinfo="text")


refresh = st.session_state.get("refresh_seconds", 5)
if page == "Live Trading":
    selected = session_pick("live-session")
    controls = st.columns(3)
    window = controls[0].selectbox("Chart range", list(RANGES), index=2)
    options = [name for name in MODEL_KEYS if selected and name in state(selected["id"])] or list(MODEL_KEYS)
    selected_model = controls[1].selectbox("Model", options)
    show_holds = controls[2].checkbox("Show Hold decisions")
    overlay = st.multiselect("Other portfolios", [model for model in options if model != selected_model])

    @st.fragment(run_every=refresh)
    def live():
        quote, health, active, recent = tick_info()
        a, b, c = st.columns(3)
        a.metric("BTC / USD", f"${quote['price']:,.2f}" if recent else "Unavailable",
                 f"{quote['change']:+.2f}%" if recent and quote.get("change") is not None else None)
        b.metric("Market feed", quote.get("source", "Waiting") if recent else "Stale or offline")
        c.metric("Model", selected_model, "Verified" if selected_model in health.get("verified_models", []) else "Engine pending", delta_color="off")
        hours = RANGES[window]
        cutoff = max(0, time() - hours * HOUR) if hours else selected["started"] if selected else time()-720*HOUR
        candles = frame(rows("SELECT * FROM candles WHERE open_time>=? ORDER BY open_time", (cutoff-HOUR,)), "open_time")
        money = go.Figure(candle_trace(candles))
        if recent:
            money.add_scatter(x=[pd.to_datetime(quote["observed"], unit="s", utc=True)],
                              y=[quote["price"]], mode="markers", marker_color=ORANGE, name="Live last price")
        sid = selected["id"] if selected else None
        current_session = rows("SELECT * FROM sessions WHERE id=?", (sid,))
        stopped = bool(current_session and current_session[0]["state"] == "stopped")
        if sid:
            fills(money, [r for r in get_log("trades", sid, cutoff) if r["model"] == selected_model], selected_model)
            if show_holds:
                holds = [r for r in get_log("decisions", sid, cutoff)
                         if r["model"] == selected_model and r.get("selected_action") == 0]
                money.add_scatter(x=[pd.to_datetime(r["slot"], unit="s", utc=True) for r in holds],
                                  y=[r.get("observation_close") for r in holds], mode="markers",
                                  marker_color="#8b9bb1", name="Hold")
        money.update_layout(xaxis_rangeslider_visible=False, yaxis_title="USD")
        plot(money, f"btc-{window}-{selected_model}")
        if not sid:
            st.info("Create a session in Settings. The standalone engine runs the clock and simulated fills.")
            return
        portfolio = state(sid).get(selected_model, {})
        snapshots = get_series(sid, cutoff)
        latest = rows("SELECT * FROM snapshots WHERE session=? AND model=? ORDER BY observed DESC LIMIT 1",
                      (sid, selected_model))
        value = latest[0] if latest else {}
        cards = st.columns(5)
        cards[0].metric("Equity · last mark", f"${value.get('equity', portfolio.get('initial', 0)):,.2f}",
                        f"{value.get('return', 0):+.2%}")
        cards[1].metric("Cash", f"${portfolio.get('cash', 0):,.2f}")
        cards[2].metric("BTC", f"{portfolio.get('btc', 0):.8f}")
        cards[3].metric("Fees", f"${portfolio.get('fees', 0):,.2f}")
        cards[4].metric("Drawdown", f"{value.get('drawdown', 0):.2%}")
        st.caption(f"Net P/L ${value.get('pnl', 0):+,.2f} · Realized ${portfolio.get('realized', 0):+,.2f} · "
                   f"Unrealized ${value.get('unrealized',0):+,.2f} · Next decision "
                   f"{'session stopped' if stopped else countdown(portfolio.get('next_slot'))}")
        if not snapshots.empty:
            fig = go.Figure()
            for name in (selected_model, "Buy & hold", "Cash", *overlay):
                p = snapshots[snapshots.model.eq(name)]
                fig.add_scatter(x=p.utc, y=p.equity, name=name, line=dict(color=BLUE) if name == selected_model else None)
            fig.add_hline(y=portfolio["initial"], line_dash="dot", line_color="#687284")
            plot(fig, f"equity-{window}-{selected_model}")
            obs = snapshots[snapshots.model.eq(selected_model)]
            f = make_subplots(rows=5, cols=1, shared_xaxes=True,
                              subplot_titles=("P/L · USD", "BTC allocation", "Cash · USD", "Drawdown", "Costs · USD"))
            for i, values in enumerate((obs.pnl, obs.exposure, obs.cash, obs.drawdown, obs.fees+obs.slippage), 1):
                f.add_scatter(x=obs.utc, y=values, showlegend=False, line_color=BLUE, row=i, col=1)
            f.update_yaxes(tickformat=".0%", row=2, col=1)
            f.update_yaxes(tickformat=".0%", row=4, col=1)
            plot(f, f"details-{window}-{selected_model}", 720)

    live()
elif page in ("Model Decisions", "Trade History", "Portfolio Comparison"):
    selected = session_pick(page)
    if selected is None:
        st.info("No paper session has been created.")
        st.stop()
    sid = selected["id"]
    names = list(state(sid))
    subset = st.multiselect("Models and benchmarks", names,
                            default=names if page == "Portfolio Comparison" else [name for name in names if name in MODEL_KEYS])
    action_filter = st.multiselect("Actions", list(ACTION.values())) if page == "Model Decisions" else []
    side_filter = st.multiselect("Side", ["buy", "sell"]) if page == "Trade History" else []
    status_filter = st.multiselect("Execution status", ["pending", "filled", "hold", "suppressed", "missed", "expired", "no_fill"]) if page == "Model Decisions" else []
    start_date = st.date_input("From UTC date", value=None) if page != "Portfolio Comparison" else None
    cutoff = pd.Timestamp(start_date, tz="UTC").timestamp() if start_date is not None else 0

    @st.fragment(run_every=refresh)
    def activity():
        if page == "Portfolio Comparison":
            snapshots = get_series(sid, selected["started"])
            fig = go.Figure()
            table = []
            trades = get_log("trades", sid)
            decisions = get_log("decisions", sid)
            session_state = rows("SELECT state FROM sessions WHERE id=?", (sid,))[0]["state"]
            for name, portfolio in state(sid).items():
                current = snapshots[snapshots.model.eq(name)] if not snapshots.empty else snapshots
                if not current.empty and name in subset:
                    fig.add_scatter(x=current.utc, y=current.equity, name=name)
                latest = current.iloc[-1] if not current.empty else {}
                table.append({"portfolio": name, "seed": int(name.split("-")[-1]) if name in MODEL_KEYS else None,
                              "architecture": "LSTM" if name.startswith("R2") else
                              "64 × 64 MLP" if name.startswith("V4") else "Benchmark", "initial USD": portfolio["initial"],
                              "equity USD": latest.get("equity", portfolio["initial"]), "net P/L": latest.get("pnl", 0.),
                              "net return": latest.get("return", 0.), "BTC exposure": latest.get("exposure", 0.),
                              "max drawdown": portfolio["max_drawdown"], "trades": sum(t["model"] == name for t in trades),
                              "decisions": sum(d["model"] == name and d["status"] != "missed" for d in decisions),
                              "cost USD": portfolio["fees"]+portfolio["slippage"], "turnover": portfolio["turnover"],
                              "next decision": countdown(portfolio["next_slot"]),
                              "status": session_state})
            if not snapshots.empty:
                for prefix in ("V4", "R2"):
                    members = snapshots[snapshots.model.str.startswith(prefix + "-") & snapshots.model.isin(subset)]
                    if not members.empty:
                        aligned = members.groupby("utc").equity.agg(["mean", "count"])
                        aligned = aligned[aligned["count"] == members.model.nunique()]
                        fig.add_scatter(x=aligned.index, y=aligned["mean"], name=f"{prefix} mean · descriptive", line_dash="dot")
            plot(fig, "comparison")
            st.dataframe(table, width="stretch")
            return
        table = "trades" if page == "Trade History" else "decisions"
        results = [row for row in get_log(table, sid, cutoff) if row["model"] in subset]
        if side_filter:
            results = [row for row in results if row["side"] in side_filter]
        if table == "decisions":
            results = [r for r in results if (not action_filter or ACTION.get(r["selected_action"]) in action_filter)
                       and (not status_filter or r["status"] in status_filter)]
            if not results:
                st.info("No decisions match these filters.")
                return
            index = st.selectbox("Inspect decision", range(len(results)),
                                 format_func=lambda i: f"{time_label(results[i]['slot'])} · {results[i]['model']} · {results[i]['status']}")
            decision = results[index]
            cards = st.columns(4)
            cards[0].metric("Action", ACTION.get(decision["selected_action"], "Missed"))
            cards[1].metric("Status", decision["status"])
            cards[2].metric("Pre-decision equity", f"${decision['equity']:,.2f}" if "equity" in decision else "—")
            cards[3].metric("Next decision", countdown(state(sid)[decision["model"]]["next_slot"]))
            if "cash" in decision:
                st.caption(f"At decision · Cash ${decision['cash']:,.2f} · BTC {decision['btc']:.8f}"
                           f" · BTC allocation {decision['btc_allocation']:.2%}")
            if decision.get("probabilities"):
                fig = go.Figure(go.Bar(x=list(ACTION.values()), y=decision["probabilities"], marker_color=["#8b9bb1", GREEN, RED]))
                fig.update_yaxes(tickformat=".0%", range=[0, 1], title="Policy action probability")
                plot(fig, "probabilities", 290)
                st.caption("Policy probabilities describe the action distribution. The engine selects its highest-probability action.")
                from old_versions.bitcoin.shared.feature_processor import FEATURES
                raw, normalized = decision["raw_observation"], decision["observation"]
                st.dataframe({"Latest market feature": FEATURES, "Raw relative value": raw[253:264],
                              "Frozen normalized value": normalized[253:264]}, width="stretch")
                with st.expander("Full model input and recurrent-state status"):
                    st.dataframe({"raw": raw, "normalized": normalized}, width="stretch")
                    st.dataframe({"Portfolio feature": ("Cash allocation", "BTC allocation", "Cumulative return",
                                                       "Hourly drawdown", "Previous action"),
                                  "Model input": normalized[-5:]}, width="stretch")
                    st.json({k: decision.get(k) for k in ("checkpoint", "observation_timestamp",
                                                         "recurrent_shape", "recurrent_continuity", "seed", "version")})
            st.caption(decision.get("skip_reason") or f"Observation {time_label(decision.get('observation_timestamp'))}")
        if results:
            visible = [{k: v for k, v in r.items() if k not in ("observation", "raw_observation")} for r in results]
            st.dataframe(visible, width="stretch")
            csv, structured = st.columns(2)
            csv.download_button("Download CSV", pd.DataFrame(visible).to_csv(index=False), f"{table}.csv")
            structured.download_button("Download JSON", json.dumps(results, indent=2), f"{table}.json", "application/json")
        else:
            st.info("No executed simulated fills match these filters.")

    activity()
elif page == "Historical Replay":
    st.caption("Historical simulation · separate from live paper accounts")
    available = discover(MODELS / "ppo_v6/phase10")
    if not available:
        st.info("No saved evaluation replays found.")
        st.stop()
    key = st.selectbox("Partition · architecture · seed", sorted(available), format_func=lambda item: " · ".join(map(str, item)))
    scenario = st.selectbox("Checkpoint or scenario", ["final-standard", "best-standard", "final-cost-0", "final-cost-2",
                            "same-clock-random", "exposure-matched", "same-clock-trend"])
    episodes = [row for row in archived(available[key]) if row["scenario"] == scenario]
    index = st.selectbox("Episode / historical date", range(len(episodes)),
                         format_func=lambda i: episodes[i]["frame"].timestamp.iloc[0].isoformat())
    episode = episodes[index]
    marks = episode["frame"]
    sid = f"history-{key}-{scenario}-{index}"
    bar = st.columns(5)
    playing = bar[0].toggle("Play", key="replay-play")
    rate = bar[1].selectbox("Playback speed", ("1×", "10×", "100×", "1,000×", "Maximum"))
    if bar[2].button("Restart"):
        st.session_state[sid] = 0
    if bar[3].button("Step back"):
        st.session_state[sid] = max(0, st.session_state.get(sid, 0) - 1)
    if bar[4].button("Step forward"):
        st.session_state[sid] = min(len(marks)-1, st.session_state.get(sid, 0) + 1)
    from old_versions.bitcoin.shared.dataset_split import load_validation_partition
    split = None if key[0] == "original" else MODELS / "ppo_v6/phase10/folds" / key[0]
    permitted = load_validation_partition() if split is None else load_validation_partition(split)
    full_candles = permitted.rename(columns={"timestamp": "utc"})
    comparisons = archived(MODELS / "ppo_v6/phase10" / key[0] / "traditional_replays.jsonl.gz")
    bench_names = st.multiselect("Benchmarks", sorted({r["scenario"] for r in comparisons}), default=["Cash", "Buy and hold"])

    @st.fragment(run_every=.35 if playing else None)
    def replay():
        if playing:
            stride = {"1×": 1, "10×": 10, "100×": 100, "1,000×": 1000, "Maximum": len(marks)}[rate]
            st.session_state[sid] = min(len(marks)-1, st.session_state.get(sid, 0)+stride)
        cursor = st.slider("Elapsed hour", 0, len(marks)-1, key=sid)
        partial = marks.iloc[:cursor+1]
        start, end = partial.utc.iloc[0] if "utc" in partial else partial.timestamp.iloc[0], partial.timestamp.iloc[-1]
        prices = full_candles[(full_candles.utc >= start-pd.Timedelta(hours=1)) & (full_candles.utc < end)]
        fig = go.Figure(candle_trace(prices))
        recorded_fills = [{**r, "executed": pd.Timestamp(r["timestamp"]).timestamp(),
                           "price": r["execution_price"], "notional": r["execution_price"]*r["quantity"],
                           "slippage": r["slippage_cost"],
                           "btc_allocation": r["btc"]*r["reference_open"]/r["equity_at_open"]}
                          for r in episode["fills"] if pd.Timestamp(r["mark_timestamp"]) <= end]
        fills(fig, recorded_fills, key[1])
        fig.update_layout(xaxis_rangeslider_visible=False)
        plot(fig, "historical-btc")
        fig = go.Figure()
        fig.add_scatter(x=partial.timestamp, y=partial.portfolio_value, name=key[1], line_color=BLUE)
        for row in comparisons:
            other = row["frame"]
            if row["scenario"] in bench_names and row["episode"] == episode["episode"] and other.timestamp.equals(marks.timestamp):
                fig.add_scatter(x=partial.timestamp, y=other.portfolio_value.iloc[:cursor+1], name=row["scenario"])
        plot(fig, "historical-equity")
        mark = partial.iloc[-1]
        st.write(f"Cash ${mark.cash:,.2f} · BTC {mark.btc:.8f} · P/L ${mark.portfolio_value-partial.portfolio_value.iloc[0]:+,.2f} · Drawdown {mark.drawdown:.2%}")
        st.dataframe(partial[[col for col in ("timestamp", "portfolio_value", "cash", "btc", "drawdown",
                                             "total_fees", "step_slippage") if col in partial]].tail(24), width="stretch")
        decisions = episode.get("decisions")
        if decisions is not None:
            visible = min((cursor+11)//12, len(decisions))
            st.dataframe([{"elapsed decision hour": i*12, "action": ACTION[decisions[i]]}
                          for i in range(visible)], width="stretch")
        st.caption("Backward seeks read the saved, sequentially inferred path. The replay clock changes display speed only.")

    replay()
    if key[1] in ("R1", "R2") and scenario.startswith(("final-", "best-")):
        if st.button("Verify recurrent state at the current replay position"):
            from old_versions.bitcoin.shared.recurrent_inference import RecurrentInference
            from old_versions.bitcoin.V6.run_ppo_v6 import load_model, setup

            root = MODELS / "ppo_v6/phase10"
            folder = available[key].parent
            cost = int(scenario[-1]) if scenario.startswith("final-cost-") else 1
            env, _, _ = setup(root, key[0], folder / "feature-normalization.json", cost=cost)
            model = load_model(folder, key[1], "best" if scenario.startswith("best-") else "final", env)
            runner = RecurrentInference(model)
            observation, _ = env.reset(options={"start_time": marks.timestamp.iloc[0]})
            steps = min((st.session_state.get(sid, 0)+11)//12, len(episode["decisions"]))
            for step in range(steps):
                action = int(runner.choose(observation, step))
                if action != episode["decisions"][step]:
                    st.error("Reconstructed action differs from the saved replay.")
                    break
                observation, _, _, _, _ = env.step(action)
            else:
                st.success(f"Verified {steps} recorded decisions from episode start."
                           + (f" Hidden/cell shape {runner.state[0].shape}." if runner.state is not None else ""))
    if st.checkbox("Compare independent episode equity by elapsed time"):
        fig = go.Figure()
        for individual in episodes:
            series = individual["frame"]
            fig.add_scatter(x=series.elapsed_hour, y=series.portfolio_value, name=str(series.timestamp.iloc[0]))
        mean = elapsed_mean(episodes)
        fig.add_scatter(x=mean.elapsed_hour, y=mean["mean"], name="Elapsed-hour mean", line_color=BLUE)
        plot(fig, "elapsed-mean")
elif page == "Research Overview":
    catalog = FROZEN / "consolidated_research.json"
    if not catalog.exists():
        st.info("Run python -m phase11.research to build the research catalog.")
        st.stop()
    research = read(catalog)
    totals = pd.DataFrame(research["seed_averages"])
    compare = totals[totals.version.eq("V6") & totals.checkpoint.eq("final")]
    for label, name in (("V4", "Control"), ("R2", "R2")):
        columns = st.columns(3)
        for column, (scope, title) in zip(columns, (("development", "Development"), ("original", "Original validation"), ("extra-2024", "Additional fold"))):
            record = compare[compare.configuration.eq(name) & compare.scope.eq(scope)].iloc[0]
            column.metric(f"{label} · {title}", f"{record['return']:+.2%}")
    progression = pd.DataFrame.from_dict(research["progression"], orient="index")
    fig = go.Figure(go.Bar(x=progression.index, y=100*progression.original_return, marker_color=BLUE))
    fig.update_yaxes(title="Original validation net return (%)")
    plot(fig, "research-progression")
    st.dataframe(progression, width="stretch")
    st.caption("Phase 12 · not authorized or evaluated in this application")
    records = pd.DataFrame(research["runs"])
    version = st.selectbox("Research model version", sorted(records.version.unique()))
    scope = records[records.version == version]
    cols = ["configuration", "partition", "seed", "checkpoint", "parameters", "observation_dimensions", "decisions",
            "simulated_market_hours", "training_seconds_full_run", "return", "max_drawdown", "sharpe", "sortino",
            "turnover", "fees", "slippage", "zero_cost_return", "exposure_matched_return"]
    st.dataframe(scope[cols], width="stretch")
    name = st.selectbox("Inspect feature and reward configuration", scope.index, format_func=lambda i:
                       f"{scope.loc[i, 'configuration']} · {scope.loc[i,'partition']} · seed {scope.loc[i,'seed']}")
    info = scope.loc[name]
    st.json({"architecture": info.architecture, "reward": info.reward, "observation_dimensions": info.observation_dimensions,
             "training": info.training_coverage, "evaluation_periods": info.evaluation_periods})
    st.caption("The registered Phase 11 final checkpoints are separate from these historical research runs.")
elif page == "V7 Research":
    from dashboard.v7_research import show

    show()
elif page == "Training Monitor":
    @st.fragment(run_every=max(10, refresh))
    def monitor():
        available = training_catalog()
        active = [row for row in available if row["status"] == "active"]
        st.metric("Training", len(active) if active else "Idle", f"{sum(r['status']=='completed' for r in available)} completed", delta_color="off")
        if not available:
            return
        chosen = st.selectbox("Run", available, format_func=lambda row: row["run"])
        st.dataframe([{k:v for k,v in row.items() if k not in ("telemetry", "config")} for row in available], width="stretch")
        st.progress(min(1., chosen["decisions"]/chosen["target"]), text=f"{chosen['decisions']:,} decisions · {chosen['market_hours']:,} market hours")
        series = pd.DataFrame(chosen["telemetry"])
        if not series.empty and "time/total_timesteps" in series:
            metrics = [key for key in ("rollout/ep_rew_mean", "train/policy_gradient_loss", "train/value_loss", "train/entropy",
                                        "train/approx_kl", "train/explained_variance", "train/learning_rate",
                                        "validation/mean_episode_return") if key in series]
            if metrics:
                value = st.selectbox("Telemetry metric", metrics)
                fig = go.Figure(go.Scatter(x=series["time/total_timesteps"], y=series[value], mode="lines"))
                fig.update_yaxes(title=value)
                plot(fig, "real-telemetry")
        st.caption("Training reward and validation financial return are separate recorded series.")
        st.json(chosen["config"])
    monitor()
elif page == "Model Architecture":
    manifest = read(FROZEN / "evaluation_protocol.json")
    candidate = st.selectbox("Frozen model", manifest["models"], format_func=lambda row: f"{row['role']} · seed {row['seed']}")
    meta = read(FROZEN / candidate["metadata"])
    cfg = meta["configuration"]
    st.metric("Trainable parameters", f"{meta['parameter_count']:,}")
    layers = ["269 float32 inputs"]
    if meta.get("architecture", {}).get("lstm_hidden") is not None:
        hidden = meta["architecture"]["lstm_hidden"]
        layers.append(f"Separate actor and critic LSTMs · hidden and cell (1, 1, {hidden})")
    layers.extend([f"Actor Tanh widths {cfg['actor_layers']} → Hold / Buy / Sell",
                   f"Critic Tanh widths {cfg['critic_layers']} → scalar value estimate"])
    for label in layers:
        st.markdown(f"**{label}**")
    st.json(meta)
elif page == "System Status":
    @st.fragment(run_every=refresh)
    def status():
        quote, health, active, recent = tick_info()
        st.metric("Engine", "Running" if active else "Offline")
        st.metric("SQLite", "Readable" if PAPER_DB.exists() else "Not initialized")
        st.json({**health, "latest_ticker_utc": time_label(quote.get("observed")),
                 "latest_completed_utc": time_label(health.get("latest_completed")), "ticker_current": recent,
                 "database": str(PAPER_DB)})
        active_sessions = rows("SELECT id FROM sessions WHERE state IN ('running','paused')")
        if active_sessions:
            sid = active_sessions[0]["id"]
            pending = rows("SELECT key,data FROM status WHERE key LIKE ?", (f"waiting:{sid}:%",))
            st.write("Warm-up and feed waits")
            st.dataframe(pending, width="stretch")
            decisions = get_log("decisions", sid)
            last = next((row for row in decisions if row["status"] != "missed"), None)
            st.write("Last successful decision", time_label(last["slot"]) if last else "—")
            st.write("Missed decisions", sum(row["status"] == "missed" for row in decisions))
            st.dataframe([{"model": name, "next decision": time_label(item["next_slot"]),
                           "countdown": countdown(item["next_slot"])} for name,item in state(sid).items()], width="stretch")
    status()
else:
    st.session_state["refresh_seconds"] = st.slider("Dashboard refresh seconds", 3, 30, refresh)
    selected = session_pick("settings-session")
    if selected:
        st.write("Session", selected["id"])
        st.write("Started", time_label(selected["started"]))
        st.write("State", selected["state"])
        controls = st.columns(3)
        for column, label, target in zip(controls, ("Pause execution", "Resume", "Stop and archive"), ("paused", "running", "stopped")):
            ok = selected["state"] == ("running" if target == "paused" else "paused") or (
                target == "stopped" and selected["state"] in ("running", "paused"))
            if column.button(label, disabled=not ok):
                control_session(PAPER_DB, selected["id"], target)
                st.rerun()
        st.code(f"python -m cryptorl.paper_trading --export-session {selected['id']}")
    st.caption("Paused sessions still observe and record scheduled model actions. Orders are suppressed and recurrent state advances. Stopped sessions retain their history.")
    with st.form("new-session"):
        models = st.multiselect("Active frozen models", MODEL_KEYS, default=["V4-42"])
        capital = st.number_input("Starting USD per independent portfolio", 1., value=10_000.)
        submit = st.form_submit_button("Create and start new session")
    if submit:
        try:
            initialize(PAPER_DB)
            created = create_session(PAPER_DB, models, capital)
            st.success(f"Created session {created}")
            st.rerun()
        except (ValueError, sqlite3.IntegrityError) as error:
            st.error("Stop the active session before starting another." if isinstance(error, sqlite3.IntegrityError) else str(error))

"""PortfolioRL ETF dashboard and deterministic historical replay."""

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cryptorl.etf.data import DEFAULT, load
from dashboard.charts.terminal import plot, price_figure, etf_fills
from cryptorl.etf.env import INITIAL

COLORS = ["#316ce9", "#0a9a7a", "#8757e8", "#d2861b", "#8291a7", "#c64e63"]


@st.cache_data
def read(path, revision):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def money(value):
    return f"${value:,.2f}"


def ratio(value):
    return f"{value:.2f}" if value is not None else "—"


@st.cache_data
def daily_prices(root, period, revision):
    part = "test" if period == "Frozen evaluation" else "development"
    return load(root,part,frozen=part=="test")


def show(root=DEFAULT):
    st.caption("Recorded ETF decisions and fills · Historical simulation")
    manifest = root / "dataset.json"
    if not manifest.is_file():
        st.info("Run python -m cryptorl.etf fetch to prepare historical ETF data.")
        return
    data = json.loads(manifest.read_text())
    symbols = data["universe"]
    labels = symbols + ["USD"]
    directories = {"Development": root / "development", "Frozen evaluation": root / "final"}
    available = [key for key, path in directories.items() if (path / "results.json").is_file()]
    if not available:
        st.info("Run python -m cryptorl.etf develop to train and record historical replays.")
        return
    sidebar = st.sidebar
    sidebar.header("Replay settings")
    period = sidebar.selectbox("Period", available, index=len(available)-1)
    folder = directories[period]
    results = json.loads((folder / "results.json").read_text())
    models = results.get("models") or {row["label"]: row["scores"] for row in results.get("runs", [])}
    if not models:
        st.info("Waiting for the first complete training checkpoint.")
        return
    name = sidebar.selectbox("Policy checkpoint", list(models))
    costs = {"Zero · 0 bps": 0, "Standard · 5 bps": 1, "Double · 10 bps": 2}
    scenario = sidebar.selectbox("One-way execution cost", list(costs), index=1)
    cost = costs[scenario]
    benchmarks = list(results["benchmarks"])
    selected = sidebar.multiselect("Benchmarks", benchmarks,
                                   default=[name for name in ("Monthly equal weight","SPY buy and hold") if name in benchmarks])
    speed = sidebar.select_slider("Sessions per tick", [1, 5, 21, 63], value=5)

    def archive(name):
        path = folder / f"{name}-{cost}.json.gz"
        return read(path, path.stat().st_mtime_ns)

    actor = archive(name)
    peers = {peer: archive(peer) for peer in selected}
    rows = actor["replay"]
    prices = daily_prices(root,period,(root/"dataset.json").stat().st_mtime_ns)
    frame = pd.DataFrame(rows)
    report = actor["metrics"]
    st.caption(f"{frame.date.iat[0]} to {frame.date.iat[-1]} · {len(frame):,} sessions · {', '.join(symbols)}")
    tabs = st.tabs(["Portfolio replay", "Performance", "Training"])
    with tabs[0]:
        state = f"etf-{period}-{name}-{cost}"
        st.session_state.setdefault(state, 1)
        controls = st.columns(5)
        play = controls[0].toggle("Play / Pause", key=f"{state}-play")
        if controls[1].button("Restart", key=f"{state}-restart"):
            st.session_state[state] = 1
        if controls[2].button("Step forward", key=f"{state}-step"):
            st.session_state[state] = min(len(frame), st.session_state[state]+1)
        if controls[3].button("Step back", key=f"{state}-back"):
            st.session_state[state] = max(1,st.session_state[state]-1)
        if controls[4].button("Jump to end", key=f"{state}-end"):
            st.session_state[state] = len(frame)

        @st.fragment(run_every=.35 if play else None)
        def playback():
            if play:
                st.session_state[state] = min(len(frame), st.session_state[state]+speed)
            index = st.slider("Replay session", 1, len(frame), key=state,
                              format="%d")
            visible = frame.iloc[:index]
            current = visible.iloc[-1]
            stats = st.columns(5)
            stats[0].metric("Portfolio value", money(current.equity))
            stats[1].metric("Starting capital", money(INITIAL))
            stats[2].metric("Net profit / loss", money(current.equity-INITIAL))
            stats[3].metric("Cash", money(current.cash))
            stats[4].metric("Drawdown", f"{current.drawdown:.2%}")
            st.caption(f"Decision {current.decision} · Next-open execution {current.date} · Intensity {current.intensity:.1%}")
            left, right = st.columns([2,1])
            with left:
                fig = go.Figure(go.Scatter(x=visible.date, y=visible.equity, name=name, line={"color": COLORS[0]}))
                for peer, data in peers.items():
                    player = data["replay"][:index]
                    fig.add_scatter(x=[row["date"] for row in player], y=[row["equity"] for row in player], name=peer)
                st.subheader("Portfolio equity")
                plot(fig, f"{state}-equity")
            with right:
                st.subheader("Current allocation")
                fig = go.Figure(go.Pie(labels=labels, values=current.weights, hole=.65,
                                       marker_colors=COLORS[:len(labels)]))
                plot(fig, f"{state}-allocation")
            holdings = []
            earlier = frame.iloc[index-2] if index > 1 else None
            before = ([qty*price for qty,price in zip(earlier.shares,current.open)] + [earlier.cash]
                      if earlier is not None else [0.]*len(symbols)+[INITIAL])
            after = [qty*price for qty,price in zip(current.shares,current.open)] + [current.cash]
            for j, symbol in enumerate(labels):
                cash = j == len(symbols)
                holdings.append({"Instrument": symbol, "Adjusted units": None if cash else current.shares[j],
                                 "Value": current.cash if cash else current.shares[j]*current.close[j],
                                 "Current %": 100*current.weights[j], "Target %": 100*current.target[j],
                                 "Executed change at open (pp)": 100*(after[j]/sum(after)-before[j]/sum(before))})
            st.dataframe(holdings, hide_index=True, width="stretch")
            price_symbol = st.selectbox("ETF price and fills", symbols, key=f"{state}-symbol")
            j = symbols.index(price_symbol)
            daily = prices[price_symbol].loc[visible.date.iat[0]:visible.date.iat[-1]]
            fig = price_figure(daily,price_symbol+" · Adjusted daily")
            marked = [{**row,"resulting_units":dict(zip(symbols,row["shares"]))} for row in rows[:index]]
            etf_fills(fig,marked,price_symbol,name)
            plot(fig, f"{state}-price", 440)
            st.dataframe(visible[["decision","date","intensity","target","weights","costs"]].tail(15),width="stretch")
            alloc = pd.DataFrame(visible.weights.tolist(), columns=labels, index=visible.date)
            st.subheader("Allocation over time")
            fig = go.Figure()
            for j, symbol in enumerate(labels):
                fig.add_scatter(x=alloc.index, y=alloc[symbol], name=symbol, stackgroup="allocation",
                                line={"color":COLORS[j % len(COLORS)]})
            fig.update_yaxes(tickformat=".0%", range=[0,1])
            plot(fig, f"{state}-weights", 290)
            st.dataframe(current.trades, hide_index=True, width="stretch")
            st.caption(f"Session costs {money(current.costs)} · Cumulative costs {money(visible.costs.sum())} · Gross turnover {visible.turnover.sum():.2f}×")

        playback()
    with tabs[1]:
        rows = []
        for label, scores in [(name, report), *[(key, peer["metrics"]) for key, peer in peers.items()]]:
            rows.append({"Series": label, "Net return": f"{scores['net_return']:.2%}", "CAGR": f"{scores['cagr']:.2%}",
                         "Annual volatility": f"{scores['volatility']:.2%}", "Sharpe": ratio(scores["sharpe"]),
                         "Sortino": ratio(scores["sortino"]), "Calmar": ratio(scores["calmar"]),
                         "Max drawdown": f"{scores['max_drawdown']:.2%}", "Costs": money(scores["costs"]),
                         "Trades": scores["trades"], "Longest no-trade streak": scores["longest_no_trade"]})
        st.dataframe(rows, hide_index=True, width="stretch")
        st.line_chart(frame.set_index("date")[["drawdown"]], y_label="Drawdown")
        if "success" in results:
            st.subheader("Predefined success criteria")
            st.table([{"Criterion": key.replace("_", " ").title(), "Passed": value}
                      for key,value in results["success"].items()])
    with tabs[2]:
        development = root / "development"
        logs = development / "results.json"
        if logs.exists():
            runs = json.loads(logs.read_text())["runs"]
            st.dataframe([{"Configuration": row["config"], "Seed": row["seed"], "Decisions": row["decisions"],
                           "Dev return": f"{row['scores']['1']['net_return']:.2%}",
                           "Dev Sharpe": ratio(row["scores"]["1"]["sharpe"]),
                           "Rebalances": row["scores"]["1"]["rebalances"]}
                          for row in runs], hide_index=True, width="stretch")
        detail = development / f"{name}-learning.json"
        if detail.exists():
            learning = pd.DataFrame(json.loads(detail.read_text())["rollouts"]).set_index("decisions")
            for metric in ("value_loss", "approx_kl", "explained_variance", "entropy_loss"):
                if metric in learning:
                    st.line_chart(learning[metric], y_label=metric.replace("_"," ").title())



if __name__ == "__main__":
    st.set_page_config(page_title="PortfolioRL · Replay",layout="wide")
    st.title("Historical Replay")
    show()

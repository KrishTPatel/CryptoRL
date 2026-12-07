"""Local dashboard for saved pre-test experiments. Launch with Streamlit."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from old_versions.bitcoin.phase11.implementation.dashboard_data import REPLAY_ROOT, discover, elapsed_mean, replay_records
from old_versions.bitcoin.phase11.implementation.protocol import ROOT, read


st.set_page_config(page_title="CryptoRL Research", page_icon="₿", layout="wide")
st.title("CryptoRL Research")
st.caption("Historical simulations · pre-test research artifacts")

if not (ROOT / "consolidated_research.json").exists():
    st.info("Generate the consolidated artifacts with python -m phase11.research.")
    st.stop()


@st.cache_data
def load_catalog(modified):
    return read(ROOT / "consolidated_research.json")


@st.cache_data
def load_replay(path, modified):
    return replay_records(path)


def records(path):
    return load_replay(path, path.stat().st_mtime_ns)


catalog = load_catalog((ROOT / "consolidated_research.json").stat().st_mtime_ns)
overview, results, replay = st.tabs(["Research overview", "Seed and fold results", "Hourly replay"])
with overview:
    table = pd.DataFrame(catalog["seed_averages"])
    v6 = table[table.version.eq("V6") & table.checkpoint.eq("final")]
    returns = v6.set_index(["configuration", "scope"])["return"]
    v4, r2 = st.columns(2)
    for column, label, architecture in ((v4, "V4", "Control"), (r2, "R2", "R2")):
        column.metric(f"{label} development", f"{returns[architecture, 'development']:+.2%}",
                      f"Original validation {returns[architecture, 'original']:+.2%}", delta_color="off")
        column.write(f"Additional chronological fold {returns[architecture, 'extra-2024']:+.2%}")
    st.caption("The additional fold compares R2 with the matched V4 control retrained in Phase 10.")
    progression = pd.DataFrame.from_dict(catalog["progression"], orient="index")
    fig = go.Figure(go.Bar(x=progression.index, y=100 * progression["original_return"],
                           customdata=progression["configuration"], hovertemplate="%{x} · %{customdata}<br>%{y:.2f}%"))
    fig.update_layout(yaxis_title="Original validation net return (%)", height=330)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(progression, width="stretch")
    st.caption(catalog["run_count_definition"])
    st.subheader("Phase 10 architecture comparison")
    st.dataframe(v6, width="stretch", hide_index=True)

with results:
    table = pd.DataFrame(catalog["runs"])
    version = st.selectbox("Model version", sorted(table.version.unique()), index=5)
    chosen = table[table.version == version]
    basket = st.multiselect("Configuration", sorted(chosen.configuration.unique()))
    if basket:
        chosen = chosen[chosen.configuration.isin(basket)]
    cols = ["configuration", "partition", "seed", "checkpoint", "return", "max_drawdown", "sharpe",
            "sortino", "parameters", "observation_dimensions", "decision_hours", "decisions",
            "simulated_market_hours", "training_seconds_full_run", "total_cost", "turnover", "avg_btc_exposure",
            "zero_cost_return", "exposure_matched_return"]
    st.dataframe(chosen[cols], width="stretch", hide_index=True)

with replay:
    available = discover()
    if not available:
        st.info("No saved hourly replay artifacts are available.")
        st.stop()
    options = sorted(available)
    choice = st.selectbox("Partition · architecture · seed", options, format_func=lambda item: " · ".join(map(str, item)))
    all_records = records(available[choice])
    scenarios = sorted({item["scenario"] for item in all_records})
    scenario = st.selectbox("Replay scenario", scenarios, index=scenarios.index("final-standard"))
    episodes = [record for record in all_records if record["scenario"] == scenario]
    selected = st.selectbox("Independent episode", range(len(episodes)),
                            format_func=lambda i: episodes[i]["frame"].timestamp.iloc[0].isoformat())
    comparison = records(REPLAY_ROOT / choice[0] / "traditional_replays.jsonl.gz")
    names = sorted({item["scenario"] for item in comparison})
    benchmarks = st.multiselect("Overlay benchmark equity", names,
                                default=[item for item in ("Cash", "Buy and hold") if item in names])
    current = episodes[selected]
    frame = current["frame"]
    sid = f"cursor-{choice}-{scenario}-{selected}"
    control, speed = st.columns([1, 2])
    playing = control.toggle("Play replay", value=False)
    pace = speed.select_slider("Hours per tick", options=[1, 4, 12, 24], value=12)

    @st.fragment(run_every=0.45 if playing else None)
    def player():
        if playing:
            st.session_state[sid] = min(len(frame) - 1, st.session_state.get(sid, 0) + pace)
        cursor = st.slider("Elapsed hour", 0, len(frame) - 1, key=sid)
        observed = frame.iloc[:cursor+1]
        mark = observed.iloc[-1]
        left, center, right = st.columns(3)
        left.metric("Equity", f"${mark.portfolio_value:,.2f}")
        center.metric("BTC allocation", f"{mark.btc_allocation:.1%}")
        right.metric("Drawdown", f"{mark.drawdown:.1%}")
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                            subplot_titles=("Equity", "BTC / USD and fills", "Allocation", "Drawdown"))
        def add(y, name, row, x=observed.timestamp, **options):
            fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines", **options), row=row, col=1)
        add(observed.portfolio_value, "Policy equity", 1)
        for trace in comparison:
            other = trace["frame"]
            if (trace["scenario"] in benchmarks and trace["episode"] == current["episode"]
                    and other.timestamp.equals(frame.timestamp)):
                add(other.portfolio_value.iloc[:cursor+1], trace["scenario"], 1, observed.timestamp)
        add(observed.price, "BTC close", 2)
        for side, symbol, color in (("buy", "triangle-up", "#209c78"), ("sell", "triangle-down", "#dc5a5a")):
            fills = [fill for fill in current["fills"]
                     if fill["side"] == side and pd.Timestamp(fill["mark_timestamp"]) <= mark.timestamp]
            fig.add_trace(go.Scatter(x=[fill["timestamp"] for fill in fills],
                                     y=[fill["execution_price"] for fill in fills], name=side.title(),
                                     mode="markers", marker={"symbol": symbol, "color": color, "size": 10}), row=2, col=1)
        add(observed.btc_allocation, "BTC", 3)
        add(observed.cash_allocation, "Cash", 3)
        add(observed.drawdown, "Drawdown", 4)
        fig.update_yaxes(tickformat=".0%", row=3, col=1)
        fig.update_yaxes(tickformat=".0%", row=4, col=1)
        fig.update_layout(height=785, legend={"orientation": "h", "y": -.09})
        st.plotly_chart(fig, width="stretch")

    player()
    if st.checkbox("Compare independent episode equity by elapsed time"):
        fig = go.Figure()
        for item in episodes:
            path = item["frame"]
            fig.add_scatter(x=path.elapsed_hour, y=path.portfolio_value,
                            name=path.timestamp.iloc[0].isoformat(), mode="lines")
        avg = elapsed_mean(episodes)
        fig.add_scatter(x=avg.elapsed_hour, y=avg["mean"], name="Elapsed-hour mean", mode="lines",
                        line={"color": "#222", "width": 3})
        fig.update_layout(xaxis_title="Elapsed hour", yaxis_title="Equity (USD)")
        st.plotly_chart(fig, width="stretch")

"""Read-only V7 research results and accelerated historical replay."""

import gzip
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from cryptorl.v7.data import DATA, load

LABELS = ["Hold", "Buy", "Sell"]


@st.cache_data
def read_replay(path, revision):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


@st.cache_data
def pilot_candles(revision):
    frame, _ = load(DATA)
    return frame.set_index("timestamp")[["open", "high", "low", "close"]]


def chart(figure, key):
    figure.update_layout(template="plotly_dark", uirevision=key, height=350)
    st.plotly_chart(figure, key=key, width="stretch")


def show():
    pilot = DATA / "pilot"
    screening = DATA / "phase12b" / "screening"
    budgets = sorted((item for item in screening.glob("*/results.json")), key=lambda path: int(path.parent.name))
    options = (["Original pilot"] if (pilot / "results.json").is_file() else []) + [
        f"Phase 12B · {path.parent.name} decisions" for path in budgets
    ]
    if not options:
        st.info("Run the V7 pilot or Phase 12B screen to populate the research workspace.")
        return
    study = st.selectbox("Research run", options, index=len(options)-1)
    original = study == "Original pilot"
    root = pilot if original else budgets[options.index(study) - int(options[0] == "Original pilot")].parent
    design = json.loads(((root if original else screening) / "design.json").read_text())
    st.caption(design["dataset"]["source"])
    results = json.loads((root / "results.json").read_text())
    if not original:
        fold, seed, episode = st.columns(3)
        fold_value = fold.selectbox("Fold", sorted({row["fold"] for row in results}))
        fold_rows = [row for row in results if row["fold"] == fold_value]
        seed_value = seed.selectbox("Seed", sorted({row["seed"] for row in fold_rows}))
        episode_value = episode.selectbox("Episode", sorted({row["episode"] for row in fold_rows}))
        results = [row for row in fold_rows if row["seed"] == seed_value and row["episode"] == episode_value]
        st.caption(design["folds"][fold_value-1]["episodes"][episode_value-1])
    variants = [item["variant"] for item in results if item["cost"] == 1]
    left, middle, right = st.columns(3)
    name = left.selectbox("Reward variant", variants)
    cost = middle.selectbox("Cost multiplier", [0, 1, 2], index=1)
    speed = right.selectbox("Bars per playback tick", [1, 10, 100, 1000])
    by_variant = {row["variant"]: row for row in results if row["cost"] == cost}

    def archived(variant):
        filename = f"{variant}-cost{cost}.json.gz" if original else by_variant[variant]["archive"]
        path = root / filename
        return read_replay(path, path.stat().st_mtime_ns)

    archive = archived(name)
    control = archived("Control") if "Control" in by_variant else {}
    actor = archive["V7-" + name]
    historical_candles = None
    if original and "ohlc" not in actor["steps"][0] and (DATA / "candles.csv").is_file():
        stamps = pd.to_datetime([row["decision_at"] for row in actor["steps"]], utc=True)
        candles = pilot_candles((DATA / "candles.csv").stat().st_mtime_ns)
        historical_candles = candles.reindex(stamps)
        if historical_candles.isna().any().any():
            historical_candles = None
    matches = {**control, **archive}
    for peer in ("Control", "Full") if original else ():
        if peer != name and peer in by_variant:
            key = "V7-" + peer
            matches[key] = archived(peer)[key]
    selectors = [key for key in matches if key != "V7-"+name]
    comparison = st.multiselect("Equity overlays", selectors,
                                default=[key for key in ("frozen_v4_seed42", "buy_hold") if key in selectors])
    rows = []
    for variant, result in by_variant.items():
        s = result["scores"]["V7-"+variant]
        rows.append({"variant": variant, "completed decisions": result.get("completed_decisions", design.get("budget_per_variant")),
                     "net return": s["net_return"], "max drawdown": s["max_drawdown"],
                     "Hold %": 100*s["action_rates"]["hold"], "fills/day": s["trades_per_day"],
                     "turnover": s["turnover"], "cost USD": s["fees"]+s["slippage"],
                     "flags": ", ".join(s["degeneracy"])})
    st.dataframe(rows, width="stretch")
    if not original and (pilot / "results.json").is_file():
        with st.expander("Original V7-Control and V7-Full"):
            st.caption("Original pilot scores come from one February 2025 episode at 1,024 decisions. Phase 12B scores use the selected fold and episode.")
            baseline = json.loads((pilot / "results.json").read_text())
            original_rows = []
            for row in baseline:
                variant = row["variant"]
                if variant not in ("Control", "Full") or row["cost"] != cost:
                    continue
                scores = row["scores"]["V7-" + variant]
                original_rows.append({"variant": "Pilot " + variant, "completed decisions": 1024,
                                      "net return": scores["net_return"],
                                      "Hold %": 100 * scores["action_rates"]["hold"],
                                      "fills/day": scores["trades_per_day"],
                                      "turnover": scores["turnover"]})
            st.dataframe(original_rows + [row for row in rows if row["variant"] == name], width="stretch")
    if not original:
        with st.expander("Training and reward comparisons"):
            coefficients = {}
            for stage in ("isolated", "paired", "downside", "extended", "entropy"):
                path = root / f"{stage}.json"
                if path.is_file():
                    coefficients.update(json.loads(path.read_text()))
            st.dataframe(pd.DataFrame.from_dict(coefficients, orient="index"), width="stretch")
            learning = json.loads((root / f"{by_variant[name]['run']}-learning.json").read_text())
            rollouts = pd.DataFrame(learning["rollouts"]).set_index("completed_decisions")
            for metric in ("policy_gradient_loss", "value_loss", "entropy", "approx_kl", "explained_variance"):
                if metric in rollouts:
                    st.line_chart(rollouts[metric], y_label=metric)
            st.bar_chart(pd.Series(learning["reward"]["penalty_sums"], name="Training penalty sums"))
            st.json(learning["reward"])
            progress = []
            for path in budgets:
                for row in json.loads(path.read_text()):
                    if row["variant"] == name and row["cost"] == cost and row["fold"] == fold_value and row["seed"] == seed_value and row["episode"] == episode_value:
                        score = row["scores"]["V7-"+name]
                        progress.append({"decisions": row["completed_decisions"], "Net return": score["net_return"],
                                         "Hold rate": score["action_rates"]["hold"], "Fills per day": score["trades_per_day"]})
            if progress:
                profile = pd.DataFrame(progress).set_index("decisions")
                for metric in profile:
                    st.line_chart(profile[metric], y_label=metric)
    st.caption("Frozen V4 uses its original 12-hour cadence and Coinbase hourly aggregates. These retrospective episodes overlap its Kraken refit period.")
    clock = f"v7-position-{root}-{by_variant[name].get('archive', name)}-{cost}"
    panel = st.columns(4)
    play = panel[0].toggle("Play", key="v7-play")
    if panel[1].button("Restart"):
        st.session_state[clock] = 1
    if panel[2].button("Step back"):
        st.session_state[clock] = max(1, st.session_state.get(clock, 1)-1)
    if panel[3].button("Step forward"):
        st.session_state[clock] = min(len(actor["steps"]), st.session_state.get(clock, 1)+1)

    @st.fragment(run_every=.4 if play else None)
    def playback():
        if play:
            st.session_state[clock] = min(len(actor["steps"]), st.session_state.get(clock, 1)+speed)
        n = st.slider("Five-minute decision", 1, len(actor["steps"]), key=clock)
        frame = pd.DataFrame(actor["steps"][:n])
        actual = frame.iloc[-1]
        fills = [item["fill"] for item in actor["steps"][:n] if item["fill"] is not None]
        candles = pd.DataFrame(frame.ohlc.tolist(), columns=["open", "high", "low", "close"]) if "ohlc" in frame else None
        if candles is None and historical_candles is not None:
            candles = historical_candles.iloc[:n]
        if candles is not None:
            figure = go.Figure(go.Candlestick(x=frame.decision_at, open=candles.open,
                                             high=candles.high, low=candles.low, close=candles.close,
                                             name="BTC/USD"))
            figure.update_xaxes(rangeslider_visible=False)
        else:
            figure = go.Figure(go.Scatter(x=frame.mark_at, y=frame.price, name="BTC/USD", line_color="#f6a647"))
        for side, symbol, color in (("buy", "triangle-up", "#3ed8a1"), ("sell", "triangle-down", "#fa737d")):
            transactions = [item for item in fills if item["side"] == side]
            figure.add_scatter(x=[fill["execution_at"] for fill in transactions], y=[fill["price"] for fill in transactions],
                               name=side.title(), mode="markers", marker=dict(symbol=symbol, color=color, size=10))
        chart(figure, "v7-btc")
        figure = go.Figure(go.Scatter(x=frame.mark_at, y=frame.equity, name="V7-"+name, line_color="#6498ff"))
        for key in comparison:
            values = matches[key]["steps"][:n]
            figure.add_scatter(x=[row["mark_at"] for row in values], y=[row["equity"] for row in values], name=key)
        chart(figure, "v7-equity")
        recency = f"{int(actual.minutes_since_fill)} minutes since fill" if pd.notna(actual.minutes_since_fill) else "No fill yet"
        st.write(f"{actual.decision_at} · {LABELS[actual.action]} · {actual.hold_streak} consecutive Holds · {recency}")
        st.bar_chart(pd.Series(actual.probabilities, index=LABELS, name="Policy probability"))
        st.json(actual.reward_parts)
        timeline = frame.assign(action=frame.action.map(dict(enumerate(LABELS))),
                                filled=frame.fill.notna(), fees=frame.fill.map(lambda f: f["fee"] if f else 0),
                                slippage=frame.fill.map(lambda f: f["slippage"] if f else 0))
        st.dataframe(timeline[["decision_at", "action", "filled", "probabilities", "equity", "drawdown", "hold_streak",
                               "minutes_since_fill", "reward", "fees", "slippage", "reward_parts"]], width="stretch")
        risk = make_subplots(specs=[[{"secondary_y": True}]])
        risk.add_scatter(x=frame.mark_at, y=frame.drawdown, name="Drawdown")
        risk.add_scatter(x=frame.mark_at, y=(timeline.fees+timeline.slippage).cumsum(), name="Trading costs USD", secondary_y=True)
        chart(risk, "v7-risk")

    playback()
    with st.expander("Patience and benchmark diagnostics"):
        st.json({key: matches[key]["metrics"] for key in ["V7-"+name, *comparison]})
    with st.expander("Research design and calibration"):
        st.json(design)

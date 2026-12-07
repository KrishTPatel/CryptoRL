"""Offline playback of the archived V11 evaluation."""
import os
from time import monotonic

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cryptorl.etf.data import UNIVERSE
from dashboard.charts.terminal import BLUE,etf_fills,plot
from portfoliorl.application.history import archive,cohort_curve,index
from portfoliorl.application.models import EVALUATION,read

LABELS = {"TQC100":"TQC · 100,352 decisions","PPO250":"PPO · 250,880 decisions","V1-frozen":"Original frozen PPO"}
COSTS = {"Standard costs":1,"Zero costs":0,"Double costs":2}


def money(value):
    return f"${value:,.2f}"


def playback():
    protocol,_ = index()
    st.caption("Historical simulation · V11 consumed evaluation archive · January–November 2026")
    a,b,c,d = st.columns((2,1,1,1))
    name = a.selectbox("Replay strategy",[*LABELS,*protocol["benchmarks"]],format_func=lambda x:LABELS.get(x,x))
    seed = b.selectbox("Training seed",protocol["seeds"]) if name in LABELS else None
    cost = COSTS[c.selectbox("Cost scenario",list(COSTS))]
    asset = d.selectbox("Chart asset",UNIVERSE)
    rows = archive(name,seed,cost)
    compare = st.multiselect("Compare mean seed cohorts or benchmarks",
                              [*LABELS,*protocol["benchmarks"]],
                              default=["PPO250","SPY buy and hold"],format_func=lambda x:LABELS.get(x,x))
    curves = {peer:cohort_curve(peer,cost) if peer in LABELS else archive(peer,None,cost) for peer in compare}
    key = f"{name}-{seed}-{cost}"
    if st.session_state.get("playback_key")!=key:
        st.session_state.update(playback_key=key,playing=False,position=0,next_step=0.)
    controls = st.columns((1,1,1,2))
    if controls[0].button("Play"):
        st.session_state.update(playing=True,next_step=monotonic())
    if controls[1].button("Pause"):
        st.session_state.playing=False
    if controls[2].button("Reset"):
        st.session_state.update(playing=False,position=0)
        st.session_state.pop("replay_date_"+key,None)
    speed = controls[3].selectbox("Sessions per second",[1,2,4,8,16],index=1)
    if st.session_state.playing and monotonic()>=st.session_state.next_step+1:
        elapsed = int(monotonic()-st.session_state.next_step)
        st.session_state.position=min(len(rows)-1,st.session_state.position+speed*elapsed)
        st.session_state.next_step+=elapsed
        if st.session_state.position==len(rows)-1:
            st.session_state.playing=False
    if not st.session_state.playing:
        dates = [r["date"] for r in rows]
        widget = "replay_date_"+key
        if widget not in st.session_state:
            st.session_state[widget]=dates[st.session_state.position]
        selected = st.select_slider("Replay date",options=dates,key=widget)
        st.session_state.position=dates.index(selected)
    elif "replay_date_"+key in st.session_state:
        del st.session_state["replay_date_"+key]
    last = st.session_state.position
    window = rows[:last+1]
    mark = window[-1]
    st.progress(last/(len(rows)-1),text=f"{mark['date']} · Session {last+1} of {len(rows)}")
    stats = st.columns(4)
    stats[0].metric("Simulated equity",money(mark["equity"]),f"{mark['equity']/10000-1:+.2%}")
    stats[1].metric("Cash",money(mark["cash"]))
    stats[2].metric("Drawdown",f"{mark['drawdown']:.2%}")
    stats[3].metric("Execution costs",money(sum(r["costs"] for r in window)))
    equity,market,allocation,decisions = st.tabs(["Equity & benchmarks","Market & fills","Allocation & costs","Recorded decisions"])
    with equity:
        chart = go.Figure(go.Scatter(x=[r["date"] for r in window],y=[r["equity"] for r in window],
                                     name=LABELS.get(name,name),line={"color":BLUE,"width":3},mode="lines+markers" if len(window)==1 else "lines"))
        for peer,series in curves.items():
            chart.add_scatter(x=[r["date"] for r in series[:last+1]],y=[r["equity"] for r in series[:last+1]],
                              name=LABELS.get(peer,peer)+(" · mean" if peer in LABELS else ""),line={"dash":"dot"})
        plot(chart,"v11-equity",375)
        plot(go.Figure(go.Scatter(x=[r["date"] for r in window],y=[-r["drawdown"] for r in window],
                                  fill="tozeroy",name="Drawdown")).update_yaxes(tickformat=".0%"),"v11-drawdown",195)
    with market:
        slot = UNIVERSE.index(asset)
        chart = go.Figure(go.Scatter(x=[r["date"] for r in window],y=[r["close"][slot] for r in window],
                                     name=f"{asset} adjusted close",mode="lines+markers" if len(window)==1 else "lines"))
        etf_fills(chart,window,asset,LABELS.get(name,name))
        plot(chart,"v11-asset",380)
        st.caption("Markers show actual archived simulated fills. The archive records adjusted open and close prices.")
    with allocation:
        fig = go.Figure()
        for i,symbol in enumerate((*UNIVERSE,"Cash")):
            fig.add_scatter(x=[r["date"] for r in window],y=[r["weights"][i] for r in window],name=symbol,stackgroup="allocation")
        plot(fig.update_yaxes(tickformat=".0%"),"v11-allocation",360)
        plot(go.Figure(go.Scatter(x=[r["date"] for r in window],y=[r["costs"] for r in window],name="Session costs")),"v11-costs",190)
    with decisions:
        st.write("Recorded decision and settlement")
        st.dataframe(pd.DataFrame([{"Decision close":r["decision"],"Execution session":r["date"],"Hold":r["requested_hold"],
                                    "Intensity":r["intensity"],"Actual fills":len(r["trades"]),"Target":r["target"],
                                    "Action":r["action"],"Equity":r["equity"]} for r in reversed(window[-30:])]),
                     hide_index=True,width="stretch")
        fills = [{"Session":r["date"],**trade} for r in window for trade in r["trades"]]
        if fills:
            frame = pd.DataFrame(fills)
            st.dataframe(frame.tail(20),hide_index=True,width="stretch")
            st.download_button("Export recorded fills",frame.to_csv(index=False),"v11-fills.csv")


def research():
    protocol,entries = index()
    st.caption("One-time evaluation · 229 XNYS sessions · January 2–November 30, 2026")
    results = []
    from statistics import mean
    for name in (*LABELS,*protocol["benchmarks"]):
        costs = {c:[v["metrics"] for (cohort,seed,cost),v in entries.items() if cohort==name and cost==c] for c in (0,1,2)}
        m = lambda key,c=1:mean(r[key] or 0. for r in costs[c])
        results.append({"Cohort or benchmark":LABELS.get(name,name),"Ending equity":m("ending_equity"),
                        "Net return":m("net_return"),"Sharpe":m("sharpe"),"Maximum drawdown":m("max_drawdown"),
                        "Double-cost return":m("net_return",2),"Volatility":m("volatility")})
    formatters = {c:st.column_config.NumberColumn(format="percent") for c in ("Net return","Maximum drawdown","Double-cost return","Volatility")}
    formatters["Ending equity"] = st.column_config.NumberColumn(format="dollar")
    formatters["Sharpe"] = st.column_config.NumberColumn(format="%.3f")
    st.dataframe(pd.DataFrame(results),hide_index=True,width="stretch",column_config=formatters)
    st.markdown("**TQC cleared all nine preregistered challenger gates.** The project selected TQC after comparing the locked V11 panel.")
    intervals = [r for r in read(EVALUATION/"paired-bootstrap.json")
                 if r["cohort"]=="TQC100" and r["cost"]==1 and r["reference"] in ("PPO250","SPY buy and hold")]
    st.dataframe(pd.DataFrame([{"Reference":p["reference"],"95% paired Sharpe lower":p["annualized_sharpe"][0],
                                "95% paired Sharpe upper":p["annualized_sharpe"][1]} for p in intervals]),
                 hide_index=True,width="stretch")
    st.caption("Both intervals include zero. The market path is shorter than one year and overlaps prior operational feature warm-up. The reserve is consumed.")
    st.image(str(EVALUATION/"figures/02-benchmark-equity.png"))
    st.subheader("Research progression")
    stages = [("V1","PPO baseline and frozen cohort"),("V2","Observation groups"),("V3","Reward optimization"),
              ("V4","PPO hyperparameters"),("V5","Action representation"),("V6","Network architecture"),
              ("V7","Training diversity"),("V8","SAC, TD3 and TQC. TQC passed matched-budget gates."),
              ("V9","Causal predictive features"),("V10","Policy ensembles"),
              ("V11","Locked reserve evaluation. TQC cleared nine challenger gates.")]
    st.dataframe(pd.DataFrame(stages,columns=["Version","Research question"]),hide_index=True,width="stretch")

"""PortfolioRL in the shared dark paper-trading terminal."""

import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).absolute().parents[1]))

import exchange_calendars as xc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from stable_baselines3 import PPO

from cryptorl.etf.data import DEFAULT, digest
from cryptorl.etf.env import project
from dashboard.charts.terminal import BLUE, plot, price_figure, etf_fills
from dashboard.final_replay import playback, research as final_results
from portfoliorl.application.models import RUNTIME
from portfoliorl.application.paper import account_path as final_account_path
from portfoliorl.analysis import cohort, diagnostics
from portfoliorl.engine import account_path
from portfoliorl.market_data import quote_status


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else (default if default is not None else {})


def usd(value):
    return f"${value:,.2f}"


def eastern(timestamp):
    return pd.Timestamp(timestamp).tz_convert("America/New_York").strftime("%b %d, %I:%M %p ET")


def table(frame):
    st.dataframe(frame,hide_index=True,width="stretch")


@st.cache_data
def research_data(root, revision):
    return cohort(root)


@st.cache_data
def model_parameters(path, revision):
    model = PPO.load(path,device="cpu")
    policy = model.policy
    return {
        "observation": list(model.observation_space.shape), "action":list(model.action_space.shape),
        "actor":str(policy.mlp_extractor.policy_net), "critic":str(policy.mlp_extractor.value_net),
        "parameters":sum(p.numel() for p in policy.parameters()),
        "distribution":type(policy.action_dist).__name__,
        "log_std":policy.log_std.detach().numpy().tolist(),
    }


def research(root):
    summary, series = research_data(root,(root/"final/results.json").stat().st_mtime_ns)
    models = list(summary["models"])
    rows = [summary["models"][model] for model in models]
    momentum = summary["benchmarks"]["Monthly momentum"]["1"]
    box = st.columns(4)
    box[0].metric("PPO mean net return", f"{np.mean([x['1']['net_return'] for x in rows]):.2%}")
    box[1].metric("PPO mean at double costs", f"{np.mean([x['2']['net_return'] for x in rows]):.2%}")
    box[2].metric("Monthly momentum return",f"{momentum['net_return']:.2%}")
    box[3].metric("Frozen criteria passed",f"{sum(summary['success'].values())}/{len(summary['success'])}")
    st.caption("Monthly momentum led on return, Sharpe and drawdown. All comparisons below use the frozen ETF period.")
    peers = st.multiselect("Frozen benchmarks",list(summary["benchmarks"]),
                           default=["Monthly momentum","Monthly equal weight"])
    fig = go.Figure()
    for model in [*models,*peers]:
        events = series[model]["events"]
        fig.add_scatter(x=events.index,y=events.equity,name=model)
    plot(fig,"research-equity",420)
    a, b, c, d = st.tabs(["Returns and risk","Allocation and attribution","Learned patience","Training"])
    with a:
        costs = []
        for name,data in {**summary["models"],**summary["benchmarks"]}.items():
            costs.append({"Series":name,**{f"{k}× net return":f"{data[str(k)]['net_return']:.2%}" for k in range(3)},
                          "Sharpe":data["1"]["sharpe"],"Max drawdown":f"{data['1']['max_drawdown']:.2%}"})
        table(costs)
        annual = pd.concat([series[name]["annual"].assign(series=name) for name in [*models,*peers]])
        st.bar_chart(annual,x="year",y="return",color="series",stack=False)
        risk = go.Figure()
        for name in [*models,*peers]:
            equity = series[name]["events"].equity
            risk.add_scatter(x=equity.index,y=1-equity/equity.cummax(),name=name)
        risk.update_yaxes(tickformat=".0%")
        plot(risk,"research-drawdown",260)
        table([{"Criterion":name.replace("_"," ").title(),"Passed":passed} for name,passed in summary["success"].items()])
    with b:
        model = st.selectbox("Attribution series",models+peers)
        current = series[model]
        fig = go.Figure()
        for key in current["allocation"]:
            fig.add_scatter(x=current["allocation"].index,y=current["allocation"][key],name=key,stackgroup="holdings")
        fig.update_yaxes(tickformat=".0%")
        plot(fig,"research-allocations")
        contribution = current["contribution"].cumsum()
        st.line_chart(contribution,y_label="Cumulative contribution (USD)")
        plot(go.Figure(go.Bar(x=list(contribution.columns),y=contribution.iloc[-1].tolist())),
             "research-asset-pnl",260)
        st.caption("Overnight holdings × open gap plus post-fill holdings × intraday change. Costs are deducted separately. Contributions reconcile to portfolio P/L.")
        table(current["annual"])
        table(current["regime"])
    with c:
        selection = st.selectbox("Policy",models)
        model = summary["models"][selection]["1"]
        current = series[selection]
        running = current["events"]
        stats = st.columns(3)
        stats[0].metric("Exact zero intensity", f"{model['zero_intensity']/len(running):.1%}")
        stats[1].metric("Executed rebalances", model["rebalances"])
        stats[2].metric("Longest no-fill streak", f"{model['longest_no_trade']} sessions")
        st.scatter_chart(running.reset_index(names="session"),x="session",y="intensity",color="rebalance")
        fig = go.Figure()
        fig.add_histogram(x=running.intensity,name="All decisions")
        plot(fig,"research-intensity",260)
        traded = running.loc[running.rebalance,"gross_notional"]
        if len(traded):
            fig = go.Figure(go.Histogram(x=traded,name="Executed rebalances"))
            plot(fig,"research-traded-notional",260)
        table([{"Attempted without fill":int(running.attempted_without_fill.sum()),
                "Mean gap":model["mean_sessions_between"],"Median gap":model["median_sessions_between"],
                "Turnover":model["turnover"],**current["major"]}])
        table(current["regime"])
    with d:
        runs = read(root/"development/results.json")["runs"]
        table([{"Reward":row["config"],"Seed":row["seed"],"Decisions":row["decisions"],
                "Net return":f"{row['scores']['1']['net_return']:.2%}","Sharpe":row["scores"]["1"]["sharpe"],
                "Rebalances":row["scores"]["1"]["rebalances"]} for row in runs])
        st.line_chart(pd.DataFrame([{"configuration":r["config"],"decisions":r["decisions"],
                                     "sharpe":r["scores"]["1"]["sharpe"]} for r in runs])
                      .pivot_table(index="decisions",columns="configuration",values="sharpe"))


def architecture(root, frozen):
    choice = frozen["selection"]["models"][0]
    file = root/"frozen"/f"{choice}.zip"
    if digest(file)!=frozen["checkpoint_digests"][file.name]:
        st.error("Frozen model checksum mismatch")
        return
    params = model_parameters(file,file.stat().st_mtime_ns)
    st.graphviz_chart("""digraph { rankdir=LR; bgcolor="#0c111b"; node [style=filled,color="#6a9aff",fillcolor="#182840",fontcolor=white]; edge [color="#6a9aff"]; "Completed daily bars" -> "Frozen normalization"; "Frozen normalization" -> "50 inputs"; "Portfolio state" -> "50 inputs"; "50 inputs" -> "Actor 64 × 64"; "50 inputs" -> "Critic 64 × 64"; "Actor 64 × 64" -> "Simplex + intensity"; "Simplex + intensity" -> "Next session open"; "Next session open" -> "Costs and next close"; "Costs and next close" -> "Training reward"; }""")
    st.write("Universe",", ".join(frozen["universe"]+["USD"]))
    stats = st.columns(3)
    stats[0].metric("Observation inputs",params["observation"][0])
    stats[1].metric("Continuous outputs",params["action"][0])
    stats[2].metric("Trainable parameters",f"{params['parameters']:,}")
    st.write("Independent 64 × 64 tanh actor and critic. Four ETF signals plus cash use Euclidean simplex projection. The sixth output becomes max(0, signal). Zero intensity preserves all positions.")
    st.latex(r"r_t=100ln(V_{t+1}/V_t)-0.1152814100828903,T_t")
    st.write("Turnover is gross executed notional divided by pretrade equity. Costs flow through actual simulated equity. Additional turnover aversion affects the training reward.")
    st.write("Frozen feature normalization was fitted on 2010–2018 observations. Daily inputs use returns, SMA, RSI, MACD, volatility, relative volume and cross-asset strength, plus current holdings and recent portfolio state.")
    st.json({**params,"settings":read(root/"development/design.json")["ppo"]})


def decision_rows(account, universe):
    rows = []
    for event in account.get("events",[]):
        rows.append({"ID":event.get("decision_id",f"{account['model']}:{event['date']}"),"Model":account["model"],
                     "Decision session":event["decision"],"Decision timestamp":event.get("submitted_at"),
                     "Scheduled open":event.get("modeled_open"),"Status":event.get("status","Filled" if event["trades"] else "Hold"),
                     "Current at decision":event.get("before_weights"),"Action":event.get("actual_signal",event["action"]),
                     "Target":event["target"],"Intensity":event["intensity"],"Executed change at open":event.get("execution_weight_change"),
                     "Marked allocation":event["weights"],
                     "Costs":event["costs"]})
    pending = account.get("pending")
    if pending:
        action = np.asarray(pending["action"],dtype=float)
        pieces = project(action[:-1])
        rows.append({"ID":pending.get("decision_id",f"{account['model']}:{pending['date']}"),"Model":account["model"],
                     "Decision session":pending.get("decision_session",account["last_session"]),
                     "Decision timestamp":pending["submitted_at"],"Scheduled open":pending["date"]+" 09:30 ET",
                     "Status":"Queued hold" if action[-1]<=0 else "Pending",
                     "Current at decision":pending.get("weights_before"),"Action":action.tolist(),
                     "Target":pieces.tolist(),"Intensity":max(0.,action[-1]),"Marked allocation":None,"Costs":None})
    for row in rows:
        row["Algorithm"] = account.get("algorithm","PPO")
        row["Training seed"] = account.get("seed") or int(account["model"].split("-")[1])
        row["Exact Hold"] = row["Intensity"]==0 if row["Action"] is not None else None
    return rows


def csv_download(label, rows):
    st.download_button(label,pd.DataFrame(rows).to_csv(index=False),file_name=label.lower().replace(" ","-")+".csv")


def paper_view(root, frozen, accounts, page):
    choice = st.selectbox("Paper account",list(accounts))
    universe = frozen["universe"]
    account = accounts[choice]
    now = pd.Timestamp.now(tz="UTC")
    cal = xc.get_calendar("XNYS",start=str((now-pd.Timedelta(days=15)).date()),end=str((now+pd.Timedelta(days=30)).date()))
    local = pd.Timestamp(now.tz_convert("America/New_York").date())
    prior = cal.date_to_session(local,direction="previous")
    opened = prior==local and cal.session_open(prior)<=now<cal.session_close(prior)
    last_due = prior if now>=cal.session_close(prior) else cal.previous_session(prior)
    last_close_time = cal.session_close(last_due)
    pending = account.get("pending")
    date = pd.Timestamp(pending["date"]) if pending else None
    execution = eastern(cal.session_open(date)) if date is not None and date in cal.sessions else (
        pending["date"]+" · opening session" if pending else "—")
    decision_day = date if date is not None and date in cal.sessions and date>=local else (
        prior if local==prior and now<cal.session_close(prior)+pd.Timedelta(minutes=45) else
        cal.next_session(prior))
    next_inference = eastern(cal.session_close(decision_day)+pd.Timedelta(minutes=45))
    holder = account["holdings"]
    history = account["events"]
    runtime = RUNTIME if account.get("algorithm")=="TQC" else root
    status = read(runtime/"terminal_status.json")
    heartbeat = status.get("heartbeat")
    running = bool(heartbeat and (now-pd.Timestamp(heartbeat)).total_seconds()<180)
    live_quotes = read(runtime/"quotes.json")
    cached_fallback = runtime!=root and not live_quotes.get("symbols")
    feed = (read(root/"quotes.json") if cached_fallback else live_quotes).get("symbols",{})
    watch = []
    marks = np.asarray(account["last_close"] if account.get("last_close") is not None else [0.]*len(universe)).copy()
    for j,symbol in enumerate(universe):
        entry = feed.get(symbol,{})
        available = entry.get("intervals",{})
        quote = available.get("5m") or available.get("1d")
        error = bool(entry.get("errors",{}).get("5m"))
        label = quote_status(quote,now,market_open=opened,last_close=last_close_time,fetch_error=error)
        daily = available.get("1d",{}).get("bars",[])
        reference = next((r["close"] for r in reversed(daily)
                          if str(pd.Timestamp(r["timestamp"],unit="s",tz="America/New_York").date())==account["last_session"]),None)
        if label=="Delayed" and reference:
            marks[j] *= quote["price"]/reference
        units = holder["shares"][j]
        watch.append({"Ticker":symbol,"Price":quote["price"] if quote else None,
                      "Day Δ":quote.get("daily_change") if quote else None,
                      "Day %":quote.get("daily_change_pct") if quote else None,
                      "Adjusted units":units,"Marked value":units*marks[j],
                      "Unrealized P/L":units*marks[j]-holder["basis"][j],
                      "Quote time":eastern(pd.Timestamp(quote["quote_at"],unit="s",tz="UTC")) if quote else None,
                      "Feed":label})
    equity = holder["cash"]+np.dot(holder["shares"],marks)
    for item in watch:
        item["Weight"] = item["Marked value"]/equity
    if page == "Overview":
        stats = st.columns(4)
        stats[0].metric("Equity", usd(equity), f"{(equity / 10000 - 1):+.2%}", delta_color="off")
        stats[1].metric("Cash", usd(holder["cash"]))
        stats[2].metric("Invested", usd(equity - holder["cash"]))
        stats[3].metric("Engine", "Online" if running else "Offline")
        st.caption(f"Market {'open' if opened else 'closed'} · Ledger through {account['last_session'] or 'awaiting data'}")
        if status.get("errors"):
            st.warning(" · ".join(status["errors"].values()))
        paper_order_status(pending, history, execution, next_inference)
        market_chart(feed, universe, history, choice, runtime, account)
        with st.expander("ETF watchlist"):
            st.dataframe(pd.DataFrame(watch), hide_index=True, width="stretch",
                         column_config={"Day %": st.column_config.NumberColumn(format="percent"),
                                        "Weight": st.column_config.NumberColumn(format="percent")})
        if cached_fallback and feed:
            st.caption("Showing delayed prices from the existing market cache.")
    elif page=="Portfolio Allocation":
        live_equity(runtime,choice,history,account)
        values = [*(np.array(holder["shares"])*marks),holder["cash"]]
        target = project(np.array(pending["action"][:-1])) if pending else None
        table([{"Asset":asset,"Marked value":value,"Current weight":value/equity,
                "Units":holder["shares"][j] if j<4 else None,"Cost basis":holder["basis"][j] if j<4 else None,
                "Target":float(target[j]) if target is not None else None} for j,(asset,value) in enumerate(zip([*universe,"USD"],values))])
        fig = go.Figure(go.Pie(labels=[*universe,"USD"],values=values,hole=.6))
        plot(fig,"live-current-weights")
        if history:
            frame = pd.DataFrame([r["weights"] for r in history],columns=[*universe,"USD"],index=[r["date"] for r in history])
            fig = go.Figure()
            for col in frame:
                fig.add_scatter(x=frame.index,y=frame[col],name=col,stackgroup="allocation")
            plot(fig,"paper-allocation-history")
            marks_frame = pd.DataFrame(history).set_index("date")
            daily = marks_frame.equity.pct_change()
            daily.iloc[0] = marks_frame.equity.iloc[0]/10000-1
            st.line_chart(pd.DataFrame({"Daily return":daily,"Drawdown":marks_frame.drawdown,"Total return":marks_frame.equity/10000-1}))
            contribution = diagnostics(history,universe)["contribution"].cumsum()
            st.line_chart(contribution,y_label="Paper P/L contribution (USD)")
            other = st.multiselect("Compare other paper accounts", [name for name in accounts if name != choice])
            if other:
                fig = go.Figure()
                for name in [choice,*other]:
                    events = accounts[name]["events"]
                    fig.add_scatter(x=[r["date"] for r in events],y=[r["equity"] for r in events],name=name)
                plot(fig,"paper-account-comparison")
        table(watch)
    else:
        decisions = decision_rows(account,universe)
        statuses = sorted({row["Status"] for row in decisions})
        status_filter = st.multiselect("Execution status",statuses,default=statuses)
        if decisions:
            dates = pd.to_datetime([row["Decision session"] for row in decisions]).date
            min_date,max_date = min(dates),max(dates)
            selected_dates = st.date_input("Decision dates",(min_date,max_date),min_value=min_date,max_value=max_date)
            if len(selected_dates)==2:
                first,last = selected_dates
                decisions = [row for row in decisions if first<=pd.Timestamp(row["Decision session"]).date()<=last]
        filtered = [row for row in decisions if row["Status"] in status_filter]
        if page=="Model Decisions":
            st.caption("Asset signals project to portfolio weights. Intensity = max(0, sixth output), so every target-minus-current change is multiplied by zero on a Hold.")
            if decisions and decisions[-1]["Action"] is not None:
                latest = decisions[-1]
                fig = go.Figure(go.Bar(x=[*universe,"USD"],y=latest["Target"],name="Target"))
                if latest["Current at decision"]:
                    fig.add_bar(x=[*universe,"USD"],y=latest["Current at decision"],name="Current")
                fig.update_yaxes(tickformat=".0%")
                plot(fig,"next-target",280)
            table(filtered)
        else:
            assets = st.multiselect("Asset",universe,default=universe)
            sides = st.multiselect("Side",["Buy","Sell"],default=["Buy","Sell"])
            sessions = {row["Decision session"] for row in filtered}
            fills = [{"Account":choice,"Asset":fill["symbol"],"Side":fill["side"],"Units":fill["quantity"],
                      "Price":fill["price"],"Notional":fill["price"]*fill["quantity"],"Fee":fill["fee"],
                      "Slippage":fill["slippage"],"Order":fill.get("order_id"),"Execution":event["modeled_open"],
                      "Decision":event.get("submitted_at",event["decision"]),"Equity":event["equity"],
                      "Resulting units":event["shares"][universe.index(fill["symbol"])]}
                     for event in history if event["decision"] in sessions for fill in event["trades"]
                     if fill["symbol"] in assets and fill["side"] in sides]
            if fills:
                table(fills)
            else:
                st.info("No recorded fills match these filters.")
            table(filtered)
            csv_download("Export fills",fills)
            csv_download("Export snapshots",history)
        csv_download("Export decisions",filtered)


def paper_order_status(pending, history, execution, next_inference):
    if pending:
        intensity = max(0., float(pending["action"][-1]))
        if intensity == 0:
            st.info(f"**Queued Hold · {pending['date']}.** The policy chose to keep its current positions. "
                    f"No orders are expected for this session. Next policy check {next_inference}.")
        else:
            st.info(f"**Queued rebalance · {intensity:.1%} intensity.** Modeled execution {execution}. "
                    f"The engine records fills after the daily bar is verified. Next policy check {next_inference}.")
    elif history:
        last = history[-1]
        status = last.get("status", "Filled" if last["trades"] else "Hold")
        st.info(f"**Last decision · {status} on {last['date']}.** Next policy check {next_inference}.")
    else:
        st.info(f"**Awaiting the first policy decision.** Next policy check {next_inference}.")


def market_chart(feed, universe, history, choice, runtime, account):
    st.subheader("Market chart")
    controls = st.columns(4)
    asset = controls[0].selectbox("Asset", [*universe, "Portfolio equity"], key="market-asset")
    if asset == "Portfolio equity":
        live_equity(runtime, choice, history, account)
        return
    entry = feed.get(asset, {})
    quote_data = entry.get("intervals", {})
    intervals = [key for key in ("1d", "60m", "15m", "5m", "1m")
                 if quote_data.get(key, {}).get("bars")]
    if not intervals:
        st.info(f"Waiting for {asset} prices. The chart appears after the engine receives market data.")
        return
    interval = controls[1].selectbox("Interval", intervals, key=f"interval-{asset}")
    windows = {"5 sessions": 5, "20 sessions": 20, "All available": None}
    horizon = windows[controls[2].selectbox("Range", list(windows), index=1)]
    style = controls[3].selectbox("Chart type", ["Line", "Candles"])
    quote = quote_data[interval]
    data = pd.DataFrame(quote["bars"])
    data.index = pd.to_datetime(data["timestamp"], unit="s", utc=True).dt.tz_convert("America/New_York")
    if horizon is not None:
        data = data.loc[data.index.normalize().isin(data.index.normalize().unique()[-horizon:])]
    if style == "Candles":
        fig = price_figure(data, asset)
    else:
        fig = go.Figure(go.Scatter(x=data.index.to_list(), y=data.close.to_list(), name=asset,
                                   mode="lines+markers" if len(data) == 1 else "lines", line_color=BLUE,
                                   hovertemplate="%{x|%b %d, %H:%M}<br>$%{y:,.2f}<extra></extra>"))
        fig.update_yaxes(title_text="Price (USD)")
    if st.checkbox("Show recorded fills", value=True):
        daily_open = {pd.Timestamp(bar["timestamp"], unit="s", tz="America/New_York").date(): bar["open"]
                      for bar in quote_data.get("1d", {}).get("bars", [])}
        chart_rows = []
        j = universe.index(asset)
        for event in history:
            stamp = event.get("modeled_open")
            if not stamp:
                continue
            local_open = pd.Timestamp(stamp).tz_convert("America/New_York")
            date = local_open.date()
            if not data.index[0].date() <= date <= data.index[-1].date() or date not in daily_open:
                continue
            ratio = daily_open[date] / event["open"][j]
            fills = [{**trade, "chart_price": trade["price"] * ratio}
                     for trade in event["trades"] if trade["symbol"] == asset]
            chart_rows.append({**event, "modeled_open": local_open.isoformat(), "trades": fills,
                               "resulting_units": dict(zip(universe, event["shares"]))})
        etf_fills(fig, chart_rows, asset, choice, live=True)
    plot(fig, f"market-{asset}-{interval}-{horizon}-{style}", 420)
    stamp = eastern(pd.Timestamp(quote["quote_at"], unit="s", tz="UTC"))
    stale = " · Cached data" if entry.get("errors", {}).get(interval) else ""
    st.caption(f"{asset} · Yahoo Finance · Last quote {stamp}{stale}")


def live_equity(root, choice, events, account):
    peer = read(root/"paper_accounts"/f"{choice}-benchmarks.json")
    labels = list(peer.get("series",{})) if peer.get("end")==account["last_session"] else []
    selected = st.multiselect("Aligned paper benchmarks",labels)
    dates = [row["date"] for row in events] or [account["last_session"]]
    values = [row["equity"] for row in events] or [account["holdings"]["equity"]]
    if not events and not account.get("last_session"):
        st.caption("Equity history starts with the first verified completed-session mark.")
        return
    fig = go.Figure(go.Scatter(x=dates,y=values,name=choice,line_color=BLUE,mode="lines+markers" if len(dates)==1 else "lines"))
    for label in selected:
        rows = peer["series"][label]
        fig.add_scatter(x=[row["date"] for row in rows],y=[row["equity"] for row in rows],name=label)
    plot(fig,"paper-equity")


def show(root=DEFAULT):
    st.set_page_config(page_title="PortfolioRL Terminal",layout="wide")
    st.sidebar.title("PortfolioRL")
    st.sidebar.caption("ETF research and paper trading · ET")
    offline = os.environ.get("PORTFOLIORL_REPLAY")=="1"
    pages = ["Historical Replay","Research Results"] if offline else [
        "Overview","Portfolio Allocation","Model Decisions","Trading History","Historical Replay","Research Results"]
    page = st.sidebar.selectbox("Workspace", pages, key="terminal-workspace")
    st.title("Paper trading" if page == "Overview" else page)
    if page=="Historical Replay":
        @st.fragment(run_every=1)
        def history():
            playback()
        history()
    elif page=="Research Results":
        final_results()
    else:
        frozen = read(root/"freeze.json")
        if not frozen:
            st.error("The original account registry is unavailable.")
            return
        models = frozen["selection"]["models"]
        @st.fragment(run_every=15 if page == "Overview" else None)
        def current():
            accounts = {f"TQC-{seed}":read(final_account_path(RUNTIME,f"TQC-{seed}")) for seed in (42,123,456)}
            accounts.update({name:read(account_path(root,name,models[0])) for name in models})
            accounts = {key:value for key,value in accounts.items() if value}
            if accounts:
                paper_view(root,frozen,accounts,page)
            else:
                st.info("No paper accounts are initialized. Start the ETF application launcher.")
        current()


if __name__=="__main__":
    show()

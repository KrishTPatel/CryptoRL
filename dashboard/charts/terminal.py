"""Chart primitives shared by the Bitcoin archive and ETF terminal."""

import plotly.graph_objects as go
import streamlit as st

BLUE, ORANGE, GREEN, RED = "#6498ff", "#f6a647", "#3ed8a1", "#fa737d"


def plot(fig, label, height=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0c111b", plot_bgcolor="#0c111b",
                      height=height, margin=dict(l=32,r=24,t=28,b=35),
                      uirevision=label, legend=dict(orientation="h"), hovermode="x")
    st.plotly_chart(fig,width="stretch",key=label)


def candles(frame, label):
    return go.Candlestick(x=frame.index,open=frame.open,high=frame.high,low=frame.low,close=frame.close,
                          name=label,increasing_line_color=GREEN,decreasing_line_color=RED)


def etf_fills(fig, rows, symbol, account, *, live=False):
    for side,color,marker in (("Buy",GREEN,"triangle-up"),("Sell",RED,"triangle-down")):
        fills = [(row,trade) for row in rows for trade in row.get("trades",[])
                 if trade["symbol"]==symbol and trade["side"]==side]
        if not fills:
            continue
        labels = []
        for row,trade in fills:
            stamp = row.get("modeled_open",row["date"]+" 09:30 ET")
            decision = row.get("submitted_at") or row["decision"]+" close ET"
            units = trade["quantity"]
            holding = row.get("resulting_units",{}).get(symbol)
            suffix = f"<br>Resulting units {holding:.4f}" if holding is not None else ""
            labels.append(f"{symbol} · {side} · {account}<br>Decision {decision}<br>Open {stamp}<br>"
                          f"{units:.4f} adjusted units @ ${trade['price']:.2f}<br>"
                          f"Notional ${units*trade['price']:.2f}<br>Fees ${trade['fee']:.2f} · "
                          f"Slippage ${trade['slippage']:.2f}{suffix}")
        fig.add_scatter(x=[row.get("modeled_open",row["date"]) if live else row["date"] for row,_ in fills],
                        y=[trade.get("chart_price",trade["price"]) for _,trade in fills],name=side,mode="markers",
                        marker=dict(color=color,symbol=marker,size=11),text=labels,hoverinfo="text")


def price_figure(frame, label):
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.8,.2],vertical_spacing=.04)
    fig.add_trace(candles(frame,label),row=1,col=1)
    fig.add_trace(go.Bar(x=frame.index,y=frame.volume,name="Volume",marker_color="#476080"),row=2,col=1)
    fig.update_xaxes(rangeslider_visible=False,showspikes=True,spikemode="across")
    return fig

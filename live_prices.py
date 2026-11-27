"""Read-only BTC/USD price chart backed by Kraken's public trade stream."""

from collections import deque
from datetime import datetime, timezone
import json
import math
from threading import Event, Lock, Thread

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect


def stream_prices(prices, status, lock, stop):
    subscription = {
        "method": "subscribe",
        "params": {"channel": "trade", "symbol": ["BTC/USD"], "snapshot": True},
    }
    while not stop.is_set():
        try:
            with connect("wss://ws.kraken.com/v2", open_timeout=5, close_timeout=1) as socket:
                socket.send(json.dumps(subscription))
                while not stop.is_set():
                    message = json.loads(socket.recv(timeout=10))
                    if message.get("success") is False:
                        raise ValueError(message.get("error", "Subscription rejected"))
                    if message.get("channel") != "trade":
                        continue
                    trades = []
                    for trade in message["data"]:
                        price = float(trade["price"])
                        timestamp = datetime.fromisoformat(trade["timestamp"])
                        if math.isfinite(price) and price > 0:
                            trades.append((trade["trade_id"], timestamp, price))
                    with lock:
                        for trade in sorted(trades):
                            if not prices or trade[0] > prices[-1][0]:
                                prices.append(trade)
                        if message.get("type") == "update" and trades:
                            status[0] = "Live · Kraken spot trades"
                        elif prices:
                            status[0] = "Kraken spot · Waiting for a new trade"
        except (OSError, WebSocketException, ValueError, KeyError, TypeError):
            with lock:
                status[0] = "Feed interrupted · Reconnecting…"
            stop.wait(2)


def show_live_prices():
    prices = deque(maxlen=600)
    status = ["Connecting to Kraken…"]
    lock, stop = Lock(), Event()

    background = "#0d1117"
    chart_background = "#111820"
    text = "#e6edf3"
    muted = "#a1adba"
    grid = "#293440"
    green = "#47e69b"

    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor=background)
    fig.subplots_adjust(left=.13, right=.96, bottom=.14, top=.77)
    fig.canvas.manager.set_window_title("CryptoRL · Live Bitcoin")
    fig.text(.13, .94, "Bitcoin / US Dollar", color=muted, fontsize=11, va="top")
    title = fig.text(.13, .885, "—", color=text, fontsize=27, va="top")
    detail = fig.text(.96, .94, status[0], color=muted, fontsize=10, ha="right", va="top")
    ax.set_facecolor(chart_background)
    line, = ax.plot([], [], color=green, linewidth=1.8, marker=".", markersize=2)
    ax.set(ylabel="Price (USD)", xlabel="Trade time (UTC)")
    ax.set_axisbelow(True)
    ax.grid(color=grid, linewidth=.7)
    ax.tick_params(colors=muted, length=0, pad=8, labelsize=9)
    ax.xaxis.label.set_color(muted)
    ax.yaxis.label.set_color(muted)
    for spine in ax.spines.values():
        spine.set_color(grid)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=timezone.utc))
    ax.yaxis.set_major_formatter("${x:,.2f}")
    last_trade_id = None

    def refresh(_):
        nonlocal last_trade_id
        with lock:
            label = status[0]
            rows = list(prices) if prices and prices[-1][0] != last_trade_id else []
        if rows:
            ids, times, values = zip(*rows)
            last_trade_id = ids[-1]
            line.set_data(times, values)
            ax.relim()
            ax.autoscale_view()
            title.set_text(f"${values[-1]:,.2f}")
        detail.set_text(label)
        detail.set_color(green if label.startswith("Live") else muted)

    fig.canvas.mpl_connect("close_event", lambda _: stop.set())
    worker = Thread(target=stream_prices, args=(prices, status, lock, stop), daemon=True)
    worker.start()
    animation = FuncAnimation(fig, refresh, interval=250, cache_frame_data=False)
    try:
        plt.show()
    finally:
        stop.set()
        if animation.event_source is not None:
            animation.event_source.stop()

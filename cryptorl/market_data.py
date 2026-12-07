"""Kraken public BTC/USD data, with streaming ticker and REST candle backfill."""

from dataclasses import dataclass
from datetime import datetime
import json
import math
from threading import Event, Lock, Thread
from time import perf_counter, time
from urllib.request import Request, urlopen

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect


HOUR = 3600
TICKER = "https://api.kraken.com/0/public/Ticker?pair=XBTUSD"
OHLC = "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=60"


@dataclass(frozen=True)
class Quote:
    observed: float
    started: float
    price: float
    bid: float | None
    ask: float | None
    source: str
    change: float | None = None
    exchange_time: float | None = None
    latency_ms: float | None = None

    def __post_init__(self):
        for field in (self.observed, self.started, self.change, self.exchange_time, self.latency_ms):
            if field is not None and not math.isfinite(field):
                raise ValueError("Invalid ticker metadata")
        for field in (self.price, self.bid, self.ask):
            if field is not None and (not math.isfinite(field) or field <= 0):
                raise ValueError("Invalid ticker price")
        if self.bid is not None and self.ask is not None and self.bid > self.ask:
            raise ValueError("Crossed ticker")

    @property
    def spread(self):
        return None if self.bid is None or self.ask is None else self.ask - self.bid


def completed_candles(result, now, *, drop_last=True):
    bars = {}
    for item in result[:-1] if drop_last else result:
        stamp, op, hi, low, close, _, vol, _ = item
        stamp = int(stamp)
        values = tuple(map(float, (op, hi, low, close, vol)))
        op, hi, low, close, vol = values
        if (stamp % HOUR or stamp + HOUR > now or not all(map(math.isfinite, values))
                or low <= 0 or low > min(op, close) or hi < max(op, close) or vol < 0):
            continue
        previous = bars.get(stamp)
        if previous is not None and previous != values:
            raise ValueError(f"Conflicting Kraken OHLC values for {stamp}")
        bars[stamp] = values
    return [(stamp, *values) for stamp, values in sorted(bars.items())]


def public(endpoint):
    start, clock = time(), perf_counter()
    request = Request(endpoint, headers={"User-Agent": "CryptoRL-Paper/1.0"})
    with urlopen(request, timeout=8) as response:
        payload = json.load(response)
    if payload["error"]:
        raise ValueError(", ".join(payload["error"]))
    result = payload["result"]
    pair = next(value for key, value in result.items() if key != "last")
    return pair, start, time(), 1000 * (perf_counter() - clock)


def rest_quote():
    item, start, observed, latency = public(TICKER)
    price = float(item["c"][0])
    reference = float(item["o"])
    return Quote(observed, start, price, float(item["b"][0]), float(item["a"][0]), "Kraken REST",
                 100 * (price / reference - 1) if reference > 0 else None, latency_ms=latency)


class KrakenFeed:
    def __init__(self):
        self._lock = Lock()
        self._stop = Event()
        self._quote = None
        self.reconnects = 0
        self.error = ""
        self.worker = Thread(target=self._stream, daemon=True)

    def start(self):
        self.worker.start()

    def close(self):
        self._stop.set()

    def _stream(self):
        delay = 1
        while not self._stop.is_set():
            try:
                with connect("wss://ws.kraken.com/v2", open_timeout=5, close_timeout=1) as socket:
                    socket.send(json.dumps({"method": "subscribe", "params": {
                        "channel": "ticker", "symbol": ["BTC/USD"]}}))
                    while not self._stop.is_set():
                        payload = json.loads(socket.recv(timeout=20))
                        if payload.get("success") is False:
                            raise ValueError(payload.get("error", "Ticker subscription rejected"))
                        if payload.get("channel") != "ticker" or payload.get("type") != "update":
                            continue
                        item = payload["data"][0]
                        observed = time()
                        exchange = item.get("timestamp")
                        exchange = datetime.fromisoformat(exchange.replace("Z", "+00:00")).timestamp() if exchange else None
                        quote = Quote(observed, observed, float(item["last"]), float(item["bid"]),
                                      float(item["ask"]), "Kraken WebSocket",
                                      float(item["change_pct"]) if "change_pct" in item else None, exchange,
                                      None if exchange is None else 1000 * max(0, observed - exchange))
                        with self._lock:
                            if (self._quote is None or exchange is None or self._quote.exchange_time is None
                                    or exchange >= self._quote.exchange_time):
                                self._quote = quote
                            self.error = ""
                        delay = 1
            except (OSError, ValueError, KeyError, TimeoutError, EOFError, RuntimeError, WebSocketException) as error:
                with self._lock:
                    self.error = str(error)
                    self.reconnects += 1
                self._stop.wait(delay)
                delay = min(delay * 2, 60)

    def ticker(self):
        with self._lock:
            quote = self._quote
        now = time()
        if (quote is not None and now - quote.observed < 10
                and (quote.exchange_time is None or -2 <= now - quote.exchange_time < 10)):
            return quote
        return rest_quote()

    def candles(self):
        pair, _, now, latency = public(OHLC)
        return completed_candles(pair, now), latency

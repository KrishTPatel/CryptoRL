"""Yahoo monitoring feed. Quote cache cannot authorize portfolio fills."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from cryptorl.etf.data import write

INTERVALS = {"1m":"5d","5m":"5d","15m":"5d","60m":"1mo","1d":"6mo"}


def yahoo(symbol, params):
    args = urlencode(params)
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        request = Request(f"https://{host}/v8/finance/chart/{symbol}?{args}", headers={"User-Agent":"Mozilla/5.0"})
        for attempt in range(2):
            try:
                with urlopen(request,timeout=12) as response:
                    body = json.load(response)
                if not body["chart"]["result"]:
                    raise ValueError("Yahoo returned no chart")
                return body
            except (OSError, ValueError, KeyError) as error:
                if isinstance(error, HTTPError) and error.code == 429:
                    retry = error.headers.get("Retry-After","")
                    if retry.isdecimal() and int(retry) > 60:
                        raise
                    sleep(max(2**attempt, int(retry) if retry.isdecimal() else 0))
                if attempt == 0:
                    continue
                failure = error
    raise failure


def parse_chart(body, symbol):
    item, = body["chart"]["result"]
    meta = item["meta"]
    if meta["symbol"] != symbol or meta["currency"] != "USD" or meta["instrumentType"] != "ETF":
        raise ValueError("Unexpected ETF quote metadata")
    quote, = item["indicators"]["quote"]
    fields = ("open","high","low","close","volume")
    rows = []
    missing = 0
    for stamp, values in zip(item["timestamp"],zip(*(quote[key] for key in fields)),strict=True):
        if any(value is None or not np.isfinite(value) for value in values):
            missing += 1
            continue
        opened,high,low,close,volume = values
        if not 0 < low <= min(opened,close) <= max(opened,close) <= high or volume < 0:
            raise ValueError("Invalid ETF candle")
        rows.append(dict(timestamp=int(stamp),**dict(zip(fields,values))))
    stamps = [row["timestamp"] for row in rows]
    if sorted(set(stamps)) != stamps or not stamps:
        raise ValueError("Duplicate, unordered, or empty candle series")
    return {"bars":rows,"missing_rows":missing,"price":float(meta["regularMarketPrice"]),
            "quote_at":int(meta["regularMarketTime"]),"daily_change":None,"daily_change_pct":None,
            "bid":None,"ask":None}


def refresh(root, symbols, intervals=("5m","1d"), now=None):
    now = now or datetime.now(timezone.utc)
    path = root/"quotes.json"
    snapshot = json.loads(path.read_text()) if path.exists() else {"symbols":{}}
    tasks = [(symbol, interval) for symbol in symbols for interval in intervals]
    def fetch(task):
        symbol, interval = task
        try:
            payload = yahoo(symbol, {"range":INTERVALS[interval],"interval":interval,"includePrePost":"false"})
            result = parse_chart(payload, symbol)
            if not np.isfinite(result["price"]) or result["price"]<=0 or result["quote_at"]>now.timestamp()+60:
                raise ValueError("Invalid or future quote")
            return symbol,interval,result,None
        except (ValueError, KeyError, TypeError, OSError) as error:
            return symbol,interval,None,str(error)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for symbol,interval,result,error in pool.map(fetch,tasks):
            entry = snapshot["symbols"].setdefault(symbol,{"intervals":{},"errors":{}})
            if error:
                entry["errors"][interval] = error
            else:
                result["fetched_at"] = now.isoformat()
                entry["intervals"][interval] = result
                entry["errors"].pop(interval,None)
    for entry in snapshot["symbols"].values():
        data = entry["intervals"]
        if "1d" not in data:
            continue
        today = pd.Timestamp(data["1d"]["quote_at"],unit="s",tz="America/New_York").date()
        earlier = [row["close"] for row in data["1d"]["bars"]
                   if pd.Timestamp(row["timestamp"],unit="s",tz="America/New_York").date()<today]
        if earlier:
            for quote in data.values():
                quote["daily_change"] = quote["price"]-earlier[-1]
                quote["daily_change_pct"] = quote["price"]/earlier[-1]-1
    snapshot["checked_at"] = now.isoformat()
    write(path,snapshot)
    return snapshot


def quote_status(quote, now, *, market_open, last_close=None, fetch_error=False):
    if not quote:
        return "Unavailable"
    if fetch_error:
        return "Cached · provider unavailable"
    age = now.timestamp()-quote["quote_at"]
    if age < -60:
        return "Invalid timestamp"
    if market_open:
        return "Delayed" if age <= 25*60 else "Stale"
    if last_close is not None and quote["quote_at"] < last_close.timestamp()-25*60:
        return "Stale · market closed"
    return "Cached · market closed"

"""Start the engine, manage sessions, or export persistent paper-trading history."""

import argparse
from contextlib import closing
import csv
import fcntl
import json
import logging
from pathlib import Path
from time import sleep, time

from cryptorl.inference import frozen_models
from cryptorl.market_data import HOUR, KrakenFeed
from cryptorl.paper_trading.engine import tick
from cryptorl.paths import PAPER_DB
from cryptorl.storage import MODEL_KEYS, connect_db, create_session, initialize


def engine(path, all_models=False, create=False):
    initialize(path)
    with path.with_suffix(".engine.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("Another paper engine is already active for this database") from error
        protocol, models = frozen_models()
        logging.info("Verified %s frozen checkpoints", len(models))
        if create:
            with closing(connect_db(path, readonly=True)) as con:
                session = con.execute("SELECT id FROM sessions WHERE state IN ('running','paused')").fetchone()
            print("Session", session["id"] if session else create_session(
                path, MODEL_KEYS if all_models else ("V4-42",)), flush=True)
        feed = KrakenFeed()
        feed.start()
        last_fetch = 0
        last_success_hour = None
        quote_retry = 0
        candle_retry = 15
        quote_delay = 5
        problems = {}
        latency = None
        try:
            while True:
                current = time()
                quote, bars = None, ()
                if current >= quote_retry:
                    try:
                        quote = feed.ticker()
                        problems.pop("ticker", None)
                        quote_delay = 5
                    except (OSError, ValueError, KeyError, TimeoutError) as error:
                        problems["ticker"] = str(error)
                        quote_retry = current + quote_delay
                        quote_delay = min(quote_delay * 2, 300)
                        logging.warning("Ticker fallback failed: %s", error)
                hour = int(current) // HOUR
                if current - last_fetch >= (600 if last_success_hour == hour else candle_retry):
                    last_fetch = current
                    try:
                        bars, latency = feed.candles()
                        last_success_hour = hour if bars and bars[-1][0] == (hour - 1) * HOUR else None
                        candle_retry = 15
                        problems.pop("candles", None)
                    except (OSError, ValueError, KeyError, TimeoutError) as error:
                        problems["candles"] = str(error)
                        candle_retry = min(candle_retry * 2, 300)
                        logging.warning("Candle backfill failed: %s", error)
                tick(path, models, protocol["environment"], quote, bars, feed_status={
                    "errors": problems, "reconnects": feed.reconnects, "websocket_error": feed.error,
                    "candle_latency_ms": latency, "ticker_latency_ms": None if quote is None else quote.latency_ms})
                sleep(5)
        except KeyboardInterrupt:
            logging.info("Paper engine stopped")
        finally:
            feed.close()


def export(path, session, output):
    output.mkdir(parents=True, exist_ok=True)
    with closing(connect_db(path, readonly=True)) as con:
        for table in ("sessions", "portfolios", "decisions", "trades", "snapshots", "audit"):
            field = "id" if table == "sessions" else "session"
            rows = [dict(row) for row in con.execute(f"SELECT * FROM {table} WHERE {field}=?", (session,))]
            for row in rows:
                if "data" in row:
                    row.update(json.loads(row.pop("data")))
            (output / f"{table}.json").write_text(json.dumps(rows, indent=2) + "\n")
            with (output / f"{table}.csv").open("w", newline="", encoding="utf-8") as f:
                if rows:
                    writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
                    writer.writeheader()
                    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=PAPER_DB)
    parser.add_argument("--start-session", action="store_true")
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--export-session")
    parser.add_argument("--output", type=Path, default=Path("runs/paper_trading/exports"))
    args = parser.parse_args()
    if args.export_session:
        export(args.db, args.export_session, args.output)
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        engine(args.db, args.all_models, args.start_session or args.all_models)


if __name__ == "__main__":
    main()

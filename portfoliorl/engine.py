"""Independent ETF scheduler and market-monitoring service."""

import argparse
import fcntl
import json
import signal
from time import monotonic, sleep

import pandas as pd

from cryptorl.etf.data import DEFAULT, write
from cryptorl.etf.env import PortfolioEnv
from cryptorl.etf.evaluate import BENCHMARKS, replay
from cryptorl.etf.paper import due_session, price_history, tick
import exchange_calendars as xc
from portfoliorl.market_data import refresh


def account_path(root, model, primary):
    return root/"paper.json" if model == primary else root/"paper_accounts"/f"{model}.json"


def run(root=DEFAULT, *, checkpoint=None, all_models=False, once=False):
    root.mkdir(parents=True, exist_ok=True)
    with (root/"terminal-engine.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        sealed = json.loads((root/"freeze.json").read_text())
        models = sealed["selection"]["models"]
        primary = models[0]
        configured = models if all_models else [checkpoint or primary]
        if any(model not in models for model in configured):
            raise ValueError("Choose a frozen cohort checkpoint")
        (root/"paper_accounts").mkdir(exist_ok=True)
        quote_clock = -1e9
        extended_clock = -1e9
        running = True

        def stop(*_):
            nonlocal running
            running = False

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        while running:
            now = pd.Timestamp.now(tz="UTC")
            failures = {}
            frame = None

            def feed(symbols, calendar, clock, eligible):
                nonlocal frame
                if frame is None:
                    frame = price_history(symbols, calendar, clock, eligible)
                return frame.copy(deep=True)

            for model in configured:
                try:
                    state = tick(root, model, account_path=account_path(root,model,primary),feed=feed,now=now)
                    events = state["events"]
                    path = root/"paper_accounts"/f"{model}-benchmarks.json"
                    if events and (not path.exists() or json.loads(path.read_text())["end"] != state["last_session"]):
                        start = events[0]["date"]
                        if frame is None:
                            calendar = xc.get_calendar("XNYS",start=str((now-pd.Timedelta(days=450)).date()),
                                                       end=str((now+pd.Timedelta(days=20)).date()))
                            feed(sealed["universe"],calendar,now,due_session(calendar,now))
                        market = frame.loc[:state["last_session"]]
                        if pd.Timestamp(start) in market.index and market.index.get_loc(start)>=200:
                            peers = {}
                            for label in BENCHMARKS:
                                env = PortfolioEnv(market,sealed["normalizer"],start=start)
                                data = replay(env,name=label)["replay"]
                                peers[label] = [{"date":row["date"],"equity":row["equity"]} for row in data]
                            write(path,{"start":start,"end":state["last_session"],"series":peers})
                except (OSError, ValueError, KeyError, TypeError) as error:
                    failures[model] = str(error)
            if monotonic()-quote_clock >= 60:
                intervals = ("5m","1d")
                if monotonic()-extended_clock >= 900:
                    intervals = ("1m","5m","15m","60m","1d")
                    extended_clock = monotonic()
                try:
                    refresh(root,sealed["universe"],intervals,now)
                except (OSError, ValueError) as error:
                    failures["monitoring"] = str(error)
                quote_clock = monotonic()
            info = {"heartbeat":pd.Timestamp.now(tz="UTC").isoformat(),"accounts":configured,"errors":failures}
            write(root/"terminal_status.json",info)
            print(json.dumps(info),flush=True)
            if once:
                break
            for _ in range(30):
                if not running:
                    break
                sleep(1)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--all-models",action="store_true")
    parser.add_argument("--once",action="store_true")
    args = parser.parse_args()
    if not run(checkpoint=args.checkpoint,all_models=args.all_models,once=args.once):
        print("ETF engine already running",flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()

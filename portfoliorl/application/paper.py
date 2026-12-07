"""Isolated final TQC accounts on the existing daily paper execution path."""
import fcntl
from pathlib import Path
from time import monotonic,sleep
import signal

import exchange_calendars as xc
import pandas as pd

from cryptorl.etf.data import UNIVERSE,write
from cryptorl.etf.env import INITIAL
from cryptorl.etf.paper import advance,due_session,price_history
from portfoliorl.application.models import RUNTIME,V11_SEAL,inventory,load_policy,read
from portfoliorl.market_data import refresh


def account_path(root, name):
    return root/"paper_accounts"/f"{name}.json"


def binding(item):
    return {"protocol":V11_SEAL,"checkpoint":item["sha256"],"normalizer":item["normalizer_sha256"]}


def initialize(root, name, item, now):
    path = account_path(root,name)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state = read(path)
        if state is None:
            state = {"model":name,"algorithm":"TQC","seed":item["seed"],"session_started_at":now.isoformat(),
                     "binding":binding(item),"last_session":None,"last_close":None,"events":[],"pending":None,
                     "holdings":{"cash":INITIAL,"equity":INITIAL,"peak":INITIAL,"drawdown":0.,"shares":[0.]*4,
                                 "basis":[0.]*4,"age":0,"recent_turnover":0.,"recent_cost":0.}}
            write(path,state)
        if state["model"]!=name or state["binding"]!=binding(item):
            raise ValueError("Existing account belongs to a different locked policy")
        return state


def tick(root, name, item, now, feed=price_history, predictor=None):
    initialize(root,name,item,now)
    path = account_path(root,name)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state = read(path)
        calendar = xc.get_calendar("XNYS",start=str((now-pd.Timedelta(days=450)).date()),
                                   end=str((now+pd.Timedelta(days=20)).date()))
        eligible = due_session(calendar,now)
        session = str(eligible.date())
        if state["last_session"]==session:
            return state
        if state["last_session"] and state["last_session"]>session:
            raise ValueError("The completed-session clock precedes the stored ledger")
        frame = feed(UNIVERSE,calendar,now,eligible)
        if (frame.empty or frame.index[-1]!=eligible or frame.index[0]<calendar.first_session or
                not frame.index.equals(calendar.sessions_in_range(frame.index[0],eligible))):
            raise ValueError("Completed ETF bars are stale or have calendar gaps")
        model = predictor if predictor is not None else load_policy(item["path"],item["sha256"])
        if predictor is None and int(model.seed)!=item["seed"]:
            raise ValueError("TQC checkpoint seed differs")
        started = pd.Timestamp(state["session_started_at"])
        if now<started:
            raise ValueError("Evaluation clock precedes account creation")
        prior = state if state["last_session"] else None
        result = advance(frame.copy(deep=True),calendar,now,{"model":name,"normalizer":item["normalizer"]},model,prior)
        result.update({key:state[key] for key in ("algorithm","seed","session_started_at","binding")})
        if result["pending"] and pd.Timestamp(result["pending"]["submitted_at"])<started:
            raise ValueError("Cannot queue an order before the account began")
        write(path,result)
        return result


def run(root=RUNTIME, *, once=False):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"terminal-engine.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        panel = inventory()
        for name,item in panel.items():
            initialize(root,name,item,pd.Timestamp.now(tz="UTC"))
        running = True
        def stop(*_):
            nonlocal running
            running = False
        signal.signal(signal.SIGINT,stop)
        signal.signal(signal.SIGTERM,stop)
        monitoring = -float("inf")
        extended = -float("inf")
        while running:
            now = pd.Timestamp.now(tz="UTC")
            frame = None
            failure = None
            errors = {}
            def shared(symbols,calendar,clock,eligible):
                nonlocal frame,failure
                if failure is not None:
                    raise failure
                if frame is None:
                    try:
                        frame = price_history(symbols,calendar,clock,eligible)
                    except (OSError,ValueError,TypeError,KeyError) as error:
                        failure = error
                        raise
                return frame
            for name,item in panel.items():
                try:
                    tick(root,name,item,now,feed=shared)
                except (OSError,ValueError,TypeError,KeyError,ArithmeticError) as error:
                    errors[name] = str(error)
            if monotonic()-monitoring>=60:
                intervals = ("5m","1d")
                if monotonic()-extended>=900:
                    intervals = ("1m","5m","15m","60m","1d")
                    extended = monotonic()
                try:
                    refresh(root,UNIVERSE,intervals,now)
                except (OSError,ValueError,TypeError,KeyError) as error:
                    errors["monitoring"] = str(error)
                monitoring = monotonic()
            info = {"heartbeat":pd.Timestamp.now(tz="UTC").isoformat(),"accounts":list(panel),"errors":errors}
            write(root/"terminal_status.json",info)
            print(info,flush=True)
            if once:
                break
            for _ in range(30):
                if not running:
                    break
                sleep(1)
    return True


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once",action="store_true")
    args = parser.parse_args()
    if not run(once=args.once):
        print("Final TQC engine already running",flush=True)
        raise SystemExit(3)

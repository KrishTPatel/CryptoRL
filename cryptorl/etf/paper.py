"""Forward-only, delayed-data ETF paper ledger. Uses no brokerage API."""

import argparse
import fcntl
import json
from pathlib import Path
from time import sleep

import exchange_calendars as xc
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from cryptorl.etf.data import DEFAULT, frozen_feature_digest, digest, parse, write
from cryptorl.etf.env import PortfolioEnv, project
from portfoliorl.market_data import yahoo


def price_history(symbols, calendar, now, eligible):
    start = now.normalize() - pd.Timedelta(days=420)
    end = now.normalize()+pd.Timedelta(days=1)
    args = {"period1": int(start.timestamp()), "period2": int(end.timestamp()),
            "interval": "1d", "events": "div,splits,capitalGains"}
    assets = {}
    for symbol in symbols:
        payload = yahoo(symbol, args)
        # Trim live/incomplete bars before price validation.
        body, = payload["chart"]["result"]
        times = pd.to_datetime(body["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
        keep = np.asarray(times.tz_localize(None).normalize() <= eligible)
        body["timestamp"] = np.asarray(body["timestamp"])[keep].tolist()
        indicators = body["indicators"]
        for key in ("quote", "adjclose"):
            for field, values in indicators[key][0].items():
                indicators[key][0][field] = np.asarray(values)[keep].tolist()
        frame, _ = parse(payload, symbol)
        if frame.index[-1] != eligible:
            raise ValueError(f"{symbol} is missing completed session {eligible.date()}")
        expected = calendar.sessions_in_range(frame.index[0], eligible)
        if not frame.index.equals(expected):
            raise ValueError(f"{symbol} has missing or unexpected sessions in paper history")
        assets[symbol] = frame
    joined = pd.concat(assets, axis=1, join="inner")
    if len(joined) < 210:
        raise ValueError("ETF feed has insufficient common history")
    return joined


def due_session(calendar, now):
    local_date = pd.Timestamp(now.tz_convert("America/New_York").date())
    eligible = calendar.date_to_session(local_date, direction="previous")
    if calendar.session_close(eligible)+pd.Timedelta(minutes=45) > now:
        eligible = calendar.previous_session(eligible)
    return eligible


def restore(env, record):
    for name in ("i", "cash", "equity", "peak", "drawdown", "recent_turnover", "recent_cost", "age"):
        setattr(env, name, record[name])
    env.shares, env.basis = (np.asarray(record[key], dtype=float) for key in ("shares","basis"))


def advance(frame, calendar, now, sealed, model, state):
    latest = frame.index[-1]
    if state:
        previous = pd.Timestamp(state["last_session"])
        if previous not in frame.index:
            raise ValueError("Last paper mark is outside fresh common feed coverage")
        if latest == previous:
            return state
        factor = np.asarray(state["last_close"]) / frame.xs("close", axis=1,level=1).loc[previous].to_numpy()
        columns = frame.columns.get_level_values(1).isin(["open","high","low","close"])
        # Vendor adjustment bases may shift on a distribution date. Keep existing units coherent.
        frame.loc[:, columns] = frame.loc[:, columns].mul(np.repeat(factor,4), axis=1)
        start = frame.index[frame.index.get_loc(previous)+1]
    else:
        start = latest
        state = {"model": sealed["model"], "events": [], "pending": None}
    env = PortfolioEnv(frame, sealed["normalizer"], start=start)
    env.reset()
    if "holdings" in state:
        restore(env, {**state["holdings"], "i": env.start})
        for _ in range(env.last-env.i):
            date = frame.index[env.i+1]
            pending = state.get("pending")
            matches = pending and pending["date"] == str(date.date())
            action = pending["action"] if matches else np.zeros(env.action_space.shape)
            weights_before = (np.r_[env.shares*env.closes[env.i],env.cash]/env.equity).tolist()
            opened = env.opens[env.i+1]
            before_open = np.r_[env.shares*opened,env.cash]
            _, _, _, _, info = env.step(action)
            after_open = np.r_[env.shares*opened,env.cash]
            info["execution_weight_change"] = (after_open/after_open.sum()-before_open/before_open.sum()).tolist()
            stamp = str(date.date())
            decision_id = f"{state['model']}:{stamp}"
            for leg, trade in enumerate(info["trades"],1):
                trade["order_id"] = f"{decision_id}:{leg}"
            status = "Filled" if info["trades"] else (
                "Hold" if matches and info["intensity"] == 0 else
                "No eligible fill" if matches else "Skipped · no queued decision"
            )
            info.update(decision_id=decision_id, status=status, before_weights=weights_before,
                        submitted_at=pending["submitted_at"] if matches else None,
                        actual_signal=info["action"] if matches else None)
            info.update(source="Delayed verified Yahoo daily bar", recorded_at=now.isoformat(),
                        modeled_open=calendar.session_open(date).isoformat(), scheduled=bool(matches))
            state["events"].append(info)
            if matches:
                state["pending"] = None
    else:
        # A new account starts at the latest verified close and submits its first future order.
        env.i = env.last
    following = calendar.next_session(latest)
    if now < calendar.session_open(following):
        action, _ = model.predict(env.observation(), deterministic=True)
        state["pending"] = {"date": str(following.date()), "action": action.tolist(),
                            "submitted_at": now.isoformat(), "decision_session": str(latest.date()),
                            "decision_id": f"{state['model']}:{following.date()}",
                            "target": project(action[:-1]).tolist(), "intensity": max(0., float(action[-1])),
                            "weights_before": (np.r_[env.shares*env.closes[env.i], env.cash]/env.equity).tolist()}
    state["last_session"] = str(latest.date())
    state["last_close"] = env.closes[env.i].tolist()
    state["holdings"] = {key: float(getattr(env,key)) for key in
                         ("cash","equity","peak","drawdown","recent_turnover","recent_cost","age")}
    state["holdings"].update(shares=env.shares.tolist(),basis=env.basis.tolist())
    return state


def tick(root, checkpoint=None, *, account_path=None, feed=None, now=None):
    manifest = root / "freeze.json"
    checksum = digest(manifest)
    if (root / "freeze.sha256").read_text().strip() != checksum:
        raise ValueError("Frozen model seal mismatch")
    protocol = json.loads(manifest.read_text())
    if (frozen_feature_digest() != protocol["feature_processor_digest"]
        or any(digest(Path(__file__).with_name(name)) != expected for name, expected in protocol["code"].items())):
        raise ValueError("Frozen ETF inference dependencies changed")
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    calendar = xc.get_calendar("XNYS", start=str((now-pd.Timedelta(days=450)).date()),
                               end=str((now+pd.Timedelta(days=20)).date()))
    eligible = due_session(calendar, now)
    path = account_path or root / "paper.json"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text()) if path.exists() else None
        if state and state.get("freeze") != checksum:
            raise ValueError("The ongoing paper account belongs to a different freeze")
        choice = checkpoint or (state["model"] if state else protocol["selection"]["models"][0])
        filename = choice+".zip"
        model_path = root / "frozen" / filename
        expected = protocol["checkpoint_digests"].get(filename)
        if not expected or digest(model_path) != expected or state and state["model"] != choice:
            raise ValueError("Use the selected frozen checkpoint for this account")
        if state and state["last_session"] == str(eligible.date()):
            return state
        model = PPO.load(model_path, device="cpu")
        reader = feed or price_history
        frame = reader(protocol["universe"], calendar, now, eligible)
        state = advance(frame, calendar, now, {**protocol,"model":choice}, model, state)
        state["freeze"] = checksum
        write(path,state)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT)
    parser.add_argument("--checkpoint")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        try:
            state = tick(args.directory,args.checkpoint)
            print(f"{state['model']} · latest mark {state['last_session']} · paper equity {state['holdings']['equity']:.2f}", flush=True)
        except (OSError, ValueError, KeyError) as exc:
            if not args.watch:
                raise
            print(f"Paper tick skipped: {exc}", flush=True)
        if not args.watch:
            break
        sleep(60)


if __name__ == "__main__":
    main()

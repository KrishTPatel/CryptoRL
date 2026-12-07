"""Standalone live simulation loop. Rendering never runs this scheduler."""

from dataclasses import asdict
import json
from time import time
from uuid import uuid4

from cryptorl.inference import distribution, observation
from cryptorl.market_data import HOUR
from cryptorl.portfolio import execute, mark
from cryptorl.storage import CLOCK, MODEL_KEYS, audit, encode, set_status, store_candles, transaction


GRACE = 600
FILL_WAIT = 120
FRESH = 20


def fresh(quote, now):
    return (quote is not None and 0 <= now - quote.observed <= FRESH
            and (quote.exchange_time is None or -2 <= now - quote.exchange_time <= FRESH))


def eligible_fill(quote, created, now):
    return fresh(quote, now) and quote.started > created and (
        quote.exchange_time is None or quote.exchange_time >= created)


def target_action(cash, btc, reference, target, fees, slip):
    btc_value = btc * reference
    difference = target * (cash + btc_value) - btc_value
    if abs(difference) <= 1e-12 * (cash + btc_value):
        return 0, 0.
    if difference > 0:
        cost = reference * (1 + slip) * (1 + fees)
        qty = difference / (reference + target * (cost - reference))
        return 1, 1. if target == 1 else min(1., qty * cost / cash)
    proceeds = reference * (1 - slip) * (1 - fees)
    qty = -difference / (reference + target * (proceeds - reference))
    return 2, 1. if target == 0 else min(1., qty / btc)


def change_decision(con, entry, status, item, now, reason=None):
    item["skip_reason"] = reason
    con.execute("UPDATE decisions SET status=?,data=? WHERE id=?", (status, encode(item), entry["id"]))
    audit(con, status, {"decision": entry["id"], "reason": reason}, now, entry["session"])


def save_decision(con, sid, name, slot, now, status, payload):
    token = uuid4().hex
    con.execute("INSERT INTO decisions VALUES(?,?,?,?,?,?,?)", (token, sid, name, slot, now, status, encode(payload)))
    audit(con, "decision", {"id": token, "slot": slot, "status": status, "model": name}, now, sid)


def decision(con, name, state, bars, slot, quote, models, session, config):
    if name in MODEL_KEYS and name not in models:
        raise ValueError(f"{name} checkpoint unavailable")
    close = bars[-1][4]
    data = {"current_btc_price": quote.price if quote is not None else close, "observation_close": close,
            "cash": state["cash"], "btc": state["btc"], "checkpoint": None, "seed": None,
            "observation_timestamp": slot, "selected_action": 0, "skip_reason": None,
            "probabilities": None, "data_freshness": "fresh" if quote else "stale ticker",
            "seed_model": name, "fraction": config["transaction_fraction"]}
    value = state["cash"] + state["btc"] * close
    data.update(equity=value, btc_allocation=state["btc"] * close / value)
    if name in models:
        entry, model, processor = models[name]
        stamp, vector, raw, _, value = observation(processor, bars, slot, state)
        previous_state = state["rnn"] if state.get("checkpoint") == entry["checkpoint_sha256"] else None
        action, probs, recurrent = distribution(model, vector, previous_state)
        state.update(rnn=recurrent, checkpoint=entry["checkpoint_sha256"])
        data.update(observation_timestamp=stamp, checkpoint=entry["checkpoint_sha256"], seed=entry["seed"],
                    version=entry["role"], probabilities=probs, observation=vector.tolist(), raw_observation=raw,
                    recurrent_shape=[1, 1, 64] if recurrent is not None else None,
                    recurrent_continuity=("continued" if previous_state else "initialized or reset")
                    if recurrent is not None else None, selected_action=action)
    elif name == "Random":
        import random

        data["selected_action"] = random.Random(f"{session}:{slot}:42").randrange(3)
    elif name == "Buy & hold" and state["btc"] == 0:
        data.update(selected_action=1, target=1.)
    elif name.startswith("Fixed "):
        target = int(name.split()[1][:-1]) / 100
        if not state.get("has_rebalanced") or (slot % 86400 == 0 and abs(data["btc_allocation"] - target) >= .05):
            action, _ = target_action(state["cash"], state["btc"], close, target, config["fee"], config["slippage"])
            data.update(selected_action=action, target=target)
    return data


def tick(path, models, config, quote=None, bars=(), *, now=None, feed_status=None):
    synthetic_clock = now is not None
    now = time() if now is None else now
    valid_quote = quote if fresh(quote, now) else None
    with transaction(path) as con:
        store_candles(con, bars)
        if quote is not None and valid_quote is not None:
            con.execute("INSERT OR IGNORE INTO quotes VALUES(?,?,?)", (quote.observed, quote.price, encode(asdict(quote))))
        sessions = con.execute("SELECT * FROM sessions WHERE state IN ('running','paused')").fetchall()
        latest = con.execute("SELECT MAX(open_time) FROM candles").fetchone()[0]
        previous = con.execute("SELECT data FROM status WHERE key='engine'").fetchone()
        heartbeat = json.loads(previous["data"])["heartbeat"] if previous else now
        usable = 0
        if latest is not None:
            for bar in con.execute("SELECT open_time FROM candles ORDER BY open_time DESC LIMIT 197"):
                if bar["open_time"] != latest - usable * HOUR:
                    break
                usable += 1
        status = {**(feed_status or {}), "heartbeat": now, "fresh": valid_quote is not None,
                  "latest_completed": None if latest is None else latest + HOUR, "verified_models": sorted(models),
                  "consecutive_warmup_hours": usable}
        set_status(con, "engine", status)
        for session in sessions:
            sid = session["id"]
            portfolios = con.execute("SELECT name,state FROM portfolios WHERE session=?", (sid,)).fetchall()
            for portfolio in portfolios:
                name, state = portfolio["name"], json.loads(portfolio["state"])
                hourly = con.execute("SELECT open_time,close FROM candles WHERE open_time>=? ORDER BY open_time",
                                     (state["last_hour"],)).fetchall()
                for bar in hourly:
                    close_time = bar["open_time"] + HOUR
                    if close_time <= now:
                        state["last_hour"] = close_time
                        if close_time > state["last_fill"]:
                            state["hourly_peak"] = max(state["hourly_peak"], state["cash"] + state["btc"] * bar["close"])
                pending = con.execute("SELECT * FROM decisions WHERE session=? AND model=? AND status='pending'",
                                      (sid, name)).fetchall()
                for row in pending:
                    item = json.loads(row["data"])
                    if now > min(row["created"] + FILL_WAIT, row["slot"] + GRACE):
                        change_decision(con, row, "expired", item, now, "no eligible fresh quote after decision")
                    elif session["state"] == "running" and eligible_fill(valid_quote, row["created"], now):
                        price = valid_quote.price
                        action, fraction = item["selected_action"], item["fraction"]
                        if "target" in item:
                            action, fraction = target_action(state["cash"], state["btc"], price, item["target"],
                                                             config["fee"], config["slippage"])
                        fill = execute(state["cash"], state["btc"], state["basis"], action, price,
                                       fraction, config["fee"], config["slippage"])
                        if fill is None:
                            change_decision(con, row, "no_fill", item, now, "zero balance or target already satisfied")
                        else:
                            before = state["cash"] + state["btc"] * price
                            after = fill.cash + fill.btc * price
                            record = {**asdict(fill), "decision_slot": row["slot"], "decision_timestamp": row["created"],
                                      "execution_timestamp": valid_quote.observed, "reference_price": price,
                                      "reference_source": valid_quote.source, "bid": valid_quote.bid,
                                      "ask": valid_quote.ask, "spread": valid_quote.spread,
                                      "delay_seconds": valid_quote.observed - row["slot"], "equity_before": before,
                                      "equity_after": after, "cash_before": state["cash"], "btc_before": state["btc"],
                                      "btc_allocation": fill.btc * price / after}
                            con.execute("INSERT INTO trades VALUES(?,?,?,?,?,?)", (
                                uuid4().hex, row["id"], sid, name, valid_quote.observed, encode(record)))
                            state.update(cash=fill.cash, btc=fill.btc, basis=fill.basis, last_fill=valid_quote.observed,
                                         realized=state["realized"] + fill.realized,
                                         fees=state["fees"] + fill.fee, slippage=state["slippage"] + fill.slippage,
                                         turnover=state["turnover"] + fill.notional / before, has_rebalanced=True)
                            change_decision(con, row, "filled", item, now)
                while (slot := state["next_slot"]) <= now:
                    status = None
                    payload = {"selected_action": None, "skip_reason": None}
                    if now - slot > GRACE or (heartbeat < slot and now - heartbeat > 60):
                        status = "missed"
                        payload["skip_reason"] = ("decision grace expired" if now - slot > GRACE
                                                  else "engine heartbeat interrupted at boundary")
                    else:
                        history = [tuple(row) for row in con.execute(
                            "SELECT * FROM candles WHERE open_time>=? AND open_time<? ORDER BY open_time",
                            (slot - 197 * HOUR, slot))]
                        continuous = (len(history) == 197 and history[-1][0] == slot - HOUR)
                        if not continuous or valid_quote is None:
                            status = "waiting"
                            status_message = "197 consecutive completed candles required" if not continuous else "fresh ticker required"
                            set_status(con, f"waiting:{sid}:{name}", status_message)
                            break
                        try:
                            payload = decision(con, name, state, history, slot, valid_quote, models, sid, config)
                        except (ValueError, FloatingPointError) as error:
                            set_status(con, f"waiting:{sid}:{name}", str(error))
                            break
                        action = payload["selected_action"]
                        state["last_action"] = action
                        status = "hold" if action == 0 else "suppressed" if session["state"] == "paused" else "pending"
                        if status == "suppressed":
                            payload["skip_reason"] = "session paused; state advanced without execution"
                        set_status(con, f"waiting:{sid}:{name}", "")
                    if status == "missed":
                        state.update(rnn=None, last_action=0)
                        if name in models:
                            entry = models[name][0]
                            payload.update(checkpoint=entry["checkpoint_sha256"], seed=entry["seed"], version=entry["role"])
                    entered = now if synthetic_clock else time()
                    save_decision(con, sid, name, slot, entered, status, payload)
                    state["next_slot"] += CLOCK
                if valid_quote is not None:
                    values = mark(state["cash"], state["btc"], state["basis"], state["initial"],
                                  valid_quote.price, state["peak"])
                    state.update(peak=values["peak"], max_drawdown=max(state["max_drawdown"], values["drawdown"]))
                    snapshot = {**{k: v for k, v in state.items() if k != "rnn"}, **values, "price": valid_quote.price,
                                "source": valid_quote.source}
                    con.execute("INSERT OR IGNORE INTO snapshots VALUES(?,?,?,?)",
                                (sid, name, valid_quote.observed, encode(snapshot)))
                con.execute("UPDATE portfolios SET state=? WHERE session=? AND name=?", (encode(state), sid, name))

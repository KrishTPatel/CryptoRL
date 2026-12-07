"""SQLite authority for sessions, prices, decisions, fills and audit history."""

from contextlib import contextmanager
import json
import sqlite3
from time import time
from uuid import uuid4

from cryptorl.paths import PAPER_DB


CLOCK = 12 * 3600
BENCHMARKS = ("Cash", "Buy & hold", "Fixed 25%", "Fixed 50%", "Fixed 75%", "Random")
MODEL_KEYS = tuple(f"{role}-{seed}" for role in ("V4", "R2") for seed in (42, 123, 456))
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, started REAL NOT NULL, state TEXT NOT NULL,
  stopped REAL, initial REAL NOT NULL, portfolio_names TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS single_session ON sessions((1)) WHERE state IN ('running','paused');
CREATE TABLE IF NOT EXISTS portfolios(session TEXT REFERENCES sessions(id), name TEXT, state TEXT NOT NULL,
  PRIMARY KEY(session,name));
CREATE TABLE IF NOT EXISTS candles(open_time INTEGER PRIMARY KEY, open REAL, high REAL, low REAL, close REAL, volume REAL);
CREATE TABLE IF NOT EXISTS quotes(observed REAL PRIMARY KEY, price REAL, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS decisions(id TEXT PRIMARY KEY, session TEXT, model TEXT, slot INTEGER,
  created REAL NOT NULL, status TEXT NOT NULL, data TEXT NOT NULL, UNIQUE(session,model,slot),
  FOREIGN KEY(session,model) REFERENCES portfolios(session,name));
CREATE TABLE IF NOT EXISTS trades(id TEXT PRIMARY KEY, decision TEXT UNIQUE REFERENCES decisions(id),
  session TEXT, model TEXT, executed REAL, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS snapshots(session TEXT, model TEXT, observed REAL, data TEXT NOT NULL,
  PRIMARY KEY(session,model,observed), FOREIGN KEY(session,model) REFERENCES portfolios(session,name));
CREATE INDEX IF NOT EXISTS snapshots_session_time ON snapshots(session, observed);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, at REAL, session TEXT, event TEXT, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS status(key TEXT PRIMARY KEY, data TEXT NOT NULL);
"""


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def connect_db(path=PAPER_DB, *, readonly=False):
    if readonly:
        con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path, timeout=15, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def initialize(path=PAPER_DB):
    con = connect_db(path)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)
    finally:
        con.close()


@contextmanager
def transaction(path=PAPER_DB):
    con = connect_db(path)
    try:
        con.execute("BEGIN IMMEDIATE")
        yield con
        con.commit()
    except BaseException:
        con.rollback()
        raise
    finally:
        con.close()


def audit(con, event, data, at, session=None):
    con.execute("INSERT INTO audit(at,session,event,data) VALUES(?,?,?,?)", (at, session, event, encode(data)))


def set_status(con, key, value):
    con.execute("INSERT INTO status VALUES(?,?) ON CONFLICT(key) DO UPDATE SET data=excluded.data", (key, encode(value)))


def create_session(path, models, initial=10_000., now=None):
    import math

    if (not models or len(set(models)) != len(models) or not set(models) <= set(MODEL_KEYS)
            or not math.isfinite(initial) or initial <= 0):
        raise ValueError("Select distinct frozen models and positive finite capital")
    now = time() if now is None else now
    names = [*models, *BENCHMARKS]
    session = uuid4().hex
    next_slot = (int(now) // CLOCK + 1) * CLOCK
    with transaction(path) as con:
        con.execute("INSERT INTO sessions VALUES(?,?,'running',NULL,?,?)",
                    (session, now, initial, encode(names)))
        for name in names:
            state = {"cash": initial, "btc": 0., "basis": 0., "realized": 0., "initial": initial,
                     "fees": 0., "slippage": 0., "turnover": 0., "peak": initial, "hourly_peak": initial,
                     "max_drawdown": 0., "last_action": 0, "next_slot": next_slot, "last_hour": int(now)//3600*3600,
                     "rnn": None, "last_fill": now}
            con.execute("INSERT INTO portfolios VALUES(?,?,?)", (session, name, encode(state)))
        audit(con, "session_started", {"models": list(models), "initial": initial}, now, session)
    return session


def control_session(path, session, state, now=None):
    allowed = {"paused": {"running"}, "running": {"paused"}, "stopped": {"paused", "running"}}
    now = time() if now is None else now
    with transaction(path) as con:
        current = con.execute("SELECT state FROM sessions WHERE id=?", (session,)).fetchone()
        if current is None or current["state"] not in allowed.get(state, set()):
            raise ValueError("Invalid session transition")
        con.execute("UPDATE sessions SET state=?, stopped=? WHERE id=?",
                    (state, now if state == "stopped" else None, session))
        if state in ("paused", "stopped"):
            pending = con.execute("SELECT id,data FROM decisions WHERE session=? AND status='pending'", (session,)).fetchall()
            for row in pending:
                item = json.loads(row["data"])
                item["skip_reason"] = f"session {state} before fill"
                con.execute("UPDATE decisions SET status='suppressed',data=? WHERE id=?", (encode(item), row["id"]))
                audit(con, "suppressed", {"decision": row["id"], "reason": item["skip_reason"]}, now, session)
        audit(con, f"session_{state}", {}, now, session)


def store_candles(con, bars):
    for row in bars:
        existing = con.execute("SELECT open,high,low,close,volume FROM candles WHERE open_time=?", (row[0],)).fetchone()
        if existing is None:
            con.execute("INSERT INTO candles VALUES(?,?,?,?,?,?)", row)
        elif tuple(existing) != tuple(row[1:]):
            # Completed candles may be corrected upstream. Retain the original decision input.
            key = f"candle_revision:{row[0]}"
            if con.execute("SELECT 1 FROM status WHERE key=?", (key,)).fetchone() is None:
                audit(con, "candle_revision_ignored", {"open_time": row[0], "received": row[1:]}, time())
                set_status(con, key, True)

"""Read only registered research artifacts and validate synchronized replay records."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPLAY_ROOT = Path("models/ppo_v6/phase10")
PARTITIONS = ("fold-1", "fold-2", "fold-3", "original", "extra-2024")


def discover(root=REPLAY_ROOT):
    results = {}
    for partition in PARTITIONS:
        branch = root / partition
        if branch.is_symlink():
            continue
        for architecture in ("Control", "MLP-Large", "R1", "R2"):
            for seed in (42, 123, 456):
                path = branch / architecture / f"seed-{seed}" / "hourly_replays.jsonl.gz"
                if path.is_file() and path.resolve().is_relative_to(root.resolve()):
                    results[partition, architecture, seed] = path
    return results


def replay_records(path):
    records, identities = [], set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            key = item["scenario"], item["episode"]
            if key in identities:
                raise ValueError("Duplicate replay episode")
            identities.add(key)
            frame = pd.DataFrame([item["initial"], *item["hours"]])
            times = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))
            if len(frame) < 2 or not (times[1:] - times[:-1] == pd.Timedelta(hours=1)).all():
                raise ValueError("Replay must contain consecutive hourly marks")
            equity = frame[["portfolio_value", "price", "cash", "btc", "drawdown"]].to_numpy()
            if not np.isfinite(equity).all() or (frame.portfolio_value <= 0).any():
                raise ValueError("Replay contains invalid marks")
            if not np.allclose(frame.portfolio_value, frame.cash + frame.btc * frame.price):
                raise ValueError("Replay equity does not reconcile")
            frame["timestamp"] = times
            frame["elapsed_hour"] = np.arange(len(frame))
            frame["btc_allocation"] = frame["btc"] * frame["price"] / frame["portfolio_value"]
            frame["cash_allocation"] = frame["cash"] / frame["portfolio_value"]
            trades = [row["trade"] for row in item["hours"] if row.get("trade")]
            for fill in trades:
                if (pd.Timestamp(fill["timestamp"]) not in times
                        or pd.Timestamp(fill["mark_timestamp"]) - pd.Timestamp(fill["timestamp"]) != pd.Timedelta(hours=1)
                        or pd.Timestamp(fill["mark_timestamp"]) not in times):
                    raise ValueError("Trade is outside its synchronized replay hour")
            records.append({**item, "frame": frame, "fills": trades})
    return records


def elapsed_mean(records):
    if not records:
        raise ValueError("No actual episodes selected")
    data = pd.concat([item["frame"][["elapsed_hour", "portfolio_value"]] for item in records])
    return data.groupby("elapsed_hour", as_index=False)["portfolio_value"].agg(["mean", "count"])

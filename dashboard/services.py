"""Read-only dashboard services. Only settings commands mutate session state."""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import os
from time import time

import pandas as pd

from cryptorl.paths import MODELS, PAPER_DB
from cryptorl.storage import connect_db
from old_versions.bitcoin.phase11.implementation.protocol import read


def rows(sql, parameters=(), path=PAPER_DB):
    if not path.exists():
        return []
    with closing(connect_db(path, readonly=True)) as con:
        results = [dict(row) for row in con.execute(sql, parameters)]
    for row in results:
        if "data" in row and isinstance(row["data"], str):
            parsed = json.loads(row.pop("data"))
            if isinstance(parsed, dict):
                row.update(parsed)
            else:
                row["value"] = parsed
    return results


def state(session, path=PAPER_DB):
    return {row["name"]: json.loads(row["state"]) for row in
            rows("SELECT * FROM portfolios WHERE session=?", (session,), path)}


def time_label(value):
    if not isinstance(value, (float, int)):
        return value or "—"
    return datetime.fromtimestamp(value, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def frame(data, clock):
    result = pd.DataFrame(data)
    if not result.empty and clock in result:
        result["utc"] = pd.to_datetime(result[clock], unit="s", utc=True)
    return result


def training_catalog(root=MODELS):
    result = []
    for path in sorted(root.glob("**/metadata.json")):
        folder = path.parent
        if not (folder / "logs").is_dir():
            continue
        try:
            meta = read(path)
            config = meta["configuration"]
            logs = sorted(folder.glob("logs*/progress.json"))
            progress = []
            summary_path = folder / "training_summary.json"
            summary = read(summary_path) if summary_path.exists() else {}
            for log in logs:
                try:
                    progress.extend(json.loads(line) for line in log.read_text().splitlines() if line)
                except (OSError, ValueError):
                    continue
            runtime = read(folder / "runtime.json") if (folder / "runtime.json").exists() else {}
            active = False
            if runtime.get("state") == "training" and time() - runtime.get("heartbeat", 0) < 120:
                try:
                    os.kill(int(runtime["pid"]), 0)
                    active = True
                except (OSError, KeyError, ValueError):
                    pass
            latest = progress[-1] if progress else {}
            decisions = summary.get("actual_timesteps", latest.get("time/total_timesteps", 0))
            elapsed = summary.get("duration_seconds", latest.get("time/elapsed_seconds"))
            target = config["total_timesteps"]
            result.append({"run": folder.relative_to(root).as_posix(), "version": meta["model_version"],
                           "seed": config["seed"], "status": "completed" if summary else "active" if active else "inactive",
                           "decisions": decisions, "target": target,
                           "market_hours": summary.get("simulated_market_hours", decisions * meta["environment"].get("decision_hours", 1)),
                           "elapsed_seconds": elapsed, "eta_seconds": elapsed / decisions * max(0, target-decisions)
                           if active and elapsed and decisions else None,
                           "telemetry": progress, "config": config})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return result

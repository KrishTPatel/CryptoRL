"""Read-only access to archived, digest-verified V11 replay records."""
from functools import lru_cache
import gzip
import json

from cryptorl.etf.data import digest
from portfoliorl.application.models import EVALUATION,V11_SEAL,read
from portfoliorl.v11.protocol import locked


@lru_cache(maxsize=2)
def index(root=EVALUATION):
    protocol,sha = locked(root)
    marker = read(root/"consumption.json")
    path = root/"financial-results.json"
    if sha!=V11_SEAL or not marker["completed"] or digest(path)!=marker["financial_results_sha256"]:
        raise ValueError("V11 replay inventory verification failed")
    entries = read(path)["results"]
    return protocol,{(row["cohort"],row["seed"],row["cost"]):row for row in entries}


@lru_cache(maxsize=32)
def archive(name,seed,cost,root=EVALUATION):
    _,entries = index(root)
    row = entries[name,seed,cost]
    path = root/row["replay"]
    if digest(path)!=row["sha256"]:
        raise ValueError("Archived replay digest differs")
    with gzip.open(path,"rt") as source:
        result = json.load(source)
    replay = result["replay"]
    if len(replay)!=229 or result["metrics"]!=row["metrics"]:
        raise ValueError("Archived replay failed the V11 content checks")
    return replay


def cohort_curve(name,cost,root=EVALUATION):
    protocol,_ = index(root)
    all_rows = [archive(name,seed,cost,root) for seed in protocol["seeds"]]
    return [{"date":rows[0]["date"],"equity":sum(row["equity"] for row in rows)/len(rows),
             "drawdown":sum(row["drawdown"] for row in rows)/len(rows)}
            for rows in zip(*all_rows,strict=True)]

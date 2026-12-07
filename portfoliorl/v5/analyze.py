"""Independent saved-trajectory timing comparisons and integrity checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from resource import RUSAGE_CHILDREN,getrusage

import torch

from cryptorl.etf.data import write
from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v4.training import SCREEN
from portfoliorl.v5.track_a import ROOT_OUT,REFERENCE,previous_integrity,read
from portfoliorl.v5.track_b import NAMES
from portfoliorl.v5.timing import diagnostics


def examine(job):
    path,row,full=job
    torch.set_num_threads(1)
    return diagnostics(path,row,full=full)


def main(output=ROOT_OUT,workers=4):
    started=monotonic()
    prior=getrusage(RUSAGE_CHILDREN)
    track_a,track_b=output/"track-a",output/"track-b"
    a=read(track_a/"results.json")
    b=read(track_b/"results.json")
    selected=read(track_b/"selection.json")
    jobs=[]
    for budget,rows in a["checkpoints"].items():
        for row in rows:
            jobs.append((V4 if int(budget)==REFERENCE else track_a,row,True))
    for row in b:
        original = row["seed"] in SEEDS
        confirmed = row["name"]=="Control" or row["name"] in selected["candidates"]
        if row["budget"]==SCREEN[-1] and ((original and confirmed) or
                                         (row["seed"]==42 and row["name"] in NAMES) or
                                         (row["seed"] in selected["extra_seeds"] and row["name"] in ("Control",selected["early_leader"]))):
            jobs.append((V4 if row.get("source")=="v4" else track_b,row,True))
        elif row["budget"] in selected["extended"] and confirmed and original:
            jobs.append((V4 if row.get("source")=="v4" else track_b,row,True))
    unique={ (row["name"],row["fold"],row["seed"],row["budget"]):(directory,row,full)
             for directory,row,full in jobs}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(examine,unique.values()))
    write(output/"timing.json",results)
    after=previous_integrity()
    before=read(track_a/"before.json")
    if before!=after:
        raise ValueError("Prior research seal or official paper ledgers changed during V5")
    write(output/"integrity-after.json",after)
    now=getrusage(RUSAGE_CHILDREN)
    wall=monotonic()-started
    write(output/"analysis-runtime.json",{"cpu_seconds":now.ru_utime+now.ru_stime-prior.ru_utime-prior.ru_stime,
                                           "wall_seconds":wall})
    print("Verified pristine prior artifacts and compared",len(results),"timing paths",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    main(workers=args.workers)

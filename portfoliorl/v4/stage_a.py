"""Run exact-incumbent learning curves independently of the search."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import argparse

from cryptorl.etf.data import write
from cryptorl.paths import ROOT
from portfoliorl.v2.protocol import FOLDS,SEEDS
from portfoliorl.v4.training import A_BUDGETS,Settings,execute

OUTPUT=ROOT/"runs/etf_v4/development"


def run(output, workers):
    output.mkdir(parents=True,exist_ok=True)
    tasks = [(str(output),"Control",asdict(Settings()),seed,fold,A_BUDGETS)
             for fold,_,_ in FOLDS for seed in SEEDS]
    write(output/"stage-a-design.json",{"config":asdict(Settings()),"budgets":list(A_BUDGETS),
                                       "cells":[[job[3],job[4]] for job in tasks]})
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(execute,task) for task in tasks]
        for future in as_completed(futures):
            result=future.result()
            rows.extend(result)
            print("Stage A",result[-1]["fold"],result[-1]["seed"],result[-1]["budget"],flush=True)
    write(output/"stage-a.json",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=OUTPUT)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    run(args.directory,args.workers)

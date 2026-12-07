"""Predeclared parameter-matched feedforward diagnostics for recurrent capacity."""

from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict

from cryptorl.etf.data import write
from portfoliorl.v6.architecture import Architecture
from portfoliorl.v6.study import OUTPUT,NAMES,read
from portfoliorl.v6.training import BUDGETS,run_cell


def run(output=OUTPUT):
    # The calculation uses only parameter counts; financial results are not inputs.
    rows=read(output/"results.json")["rows"]
    pairs={}
    for recurrent in ("LSTM16","LSTM32","LSTM64"):
        pilot=next(row for row in rows if row["name"]==recurrent and row["budget"]==BUDGETS[0])
        target=pilot["parameters"]["total"]
        width=min(range(16,192),key=lambda n:abs(2*n*n+111*n+13-target))
        label=f"Matched-{recurrent}"
        pairs[label]=(recurrent,Architecture((width,width)),target)
    design={name:{"recurrent":recurrent,"profile":asdict(cfg),"target":target,
                  "role":"capacity-matched diagnostic only, excluded from nomination"}
            for name,(recurrent,cfg,target) in pairs.items()}
    write(output/"parameter-match-plan.json",design)
    scores=[]; resources=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(run_cell,(str(output),name,cfg,42,fold,BUDGETS))
                 for name,(_,cfg,_) in pairs.items() for fold in NAMES]
        for future in as_completed(futures):
            cells,timing=future.result()
            scores.extend(cells)
            resources.append(timing)
            print("Parameter match",timing["name"],timing["fold"],flush=True)
    write(output/"parameter-matches.json",{"rows":scores,"runtime":resources})


if __name__=="__main__":
    run()

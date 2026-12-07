"""Produce verified V10 financial, diversity, and protocol artifacts."""
from collections import defaultdict
from math import isclose
from statistics import mean,stdev

from cryptorl.etf.data import write
from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v3.report import csv_write
from portfoliorl.v4.search import EARLY
from portfoliorl.v6.report import pct,table
from portfoliorl.v10.diagnostics import load
from portfoliorl.v10.inventory import FAMILIES,archived,read
from portfoliorl.v10.protocol import prepare
from portfoliorl.v10.study import OUTPUT,avg


def fields(stat):
    return {**{k:v for k,v in stat.items() if not isinstance(v,(list,dict))},
            **{f"weight_{k}":v for k,v in stat["allocation"].items()},
            **{f"intensity_{q}":v for q,v in zip(("p10","p50","p90"),stat["intensity_quantiles"])}}


def verify(output,data,inventory):
    series = []
    paired = []
    actor_calls = 0
    decisions = 0
    baselines = defaultdict(list)
    for row in data["baselines"]:
        for cost,stat in row["scores"].items():
            path = archived(row["name"],row["seed"],row["fold"],int(cost))
            if stat!=path["metrics"] or [step["date"] for step in path["replay"]]!=inventory[row["fold"]]["eligible_dates"]:
                raise ValueError("Original-policy replay does not match archived statistics")
            label = {k:row[k] for k in ("name","seed","fold")}
            series.append({**label,"group":"individual constituent","cost_multiplier":cost,**fields(stat)})
            baselines[row["name"],row["fold"],cost].append((row["seed"],stat))
    for fold,benchmarks in data["benchmarks"].items():
        for name,costs in benchmarks.items():
            for cost,stat in costs.items():
                series.append({"name":name,"fold":fold,"group":"registered benchmark","cost_multiplier":cost,**fields(stat)})
    for row in data["rows"]:
        label = {key:row[key] for key in ("name","fold","cohort","member_seeds")}
        for cost,stat in row["scores"].items():
            data_replay = load(output,row["name"],row["fold"],row["cohort"],int(cost))
            replay = data_replay["replay"]
            if stat!=data_replay["metrics"] or [r["date"] for r in replay]!=inventory[row["fold"]]["eligible_dates"]:
                raise ValueError("Ensemble dates or metrics disagree with saved replay")
            if replay[-1]["equity"]!=stat["ending_equity"]:
                raise ValueError("Ending equity disagrees with saved replay")
            for record in replay:
                cash,shares = record["cash"],record["shares"]
                if cash<0 or min(shares)<0 or not isclose(sum(record["weights"]),1.,abs_tol=1e-10):
                    raise ValueError("Ensemble exceeds portfolio constraints")
                if not isclose(cash+sum(s*c for s,c in zip(shares,record["close"])),record["equity"],abs_tol=1e-8):
                    raise ValueError("Portfolio mark does not reconcile")
                if not isclose(sum(t["fee"]+t["slippage"] for t in record["trades"]),record["costs"],abs_tol=1e-8):
                    raise ValueError("Consolidated costs fail reconciliation")
                if not any(record["member_intensity"]) and (record["intensity"] or record["trades"]):
                    raise ValueError("Unanimous Hold produced an order")
                actor_calls += len(record["member_keys"])*(2 if "-shadow63" in row["name"] and len(record["family_weights"])>1 else 1)
            decisions += len(replay)
            series.append({**label,"group":"ensemble","cost_multiplier":cost,**fields(stat)})
            for ref in FAMILIES:
                pool = baselines[ref,row["fold"],cost]
                peers = [m for seed,m in pool if seed in SEEDS] if row["cohort"]=="full" else (
                    [m for seed,m in pool if seed not in SEEDS] if row["cohort"]=="extra" else
                    [m for seed,m in pool if str(seed)==row["cohort"].removeprefix("aligned-")])
                if peers:
                    paired.append({**label,"cost_multiplier":cost,"reference":ref,
                                   **{f"delta_{k}":(stat[k] or 0.)-mean(m[k] or 0. for m in peers) for k in
                                      ("sharpe","net_return","cagr","max_drawdown","turnover","costs","volatility")}})
    csv_write(output/"per-fold-cost.csv",series)
    csv_write(output/"paired-deltas.csv",paired)
    return len(series),len(paired),decisions,actor_calls


def report(output=OUTPUT):
    prepare(output)
    state = read(output/"results.json")
    inventory = read(output/"inventory.json")
    selected = read(output/"selection.json")
    design = read(output/"design.json")
    diagnostics = read(output/"diagnostics.json")
    protocol = read(output/"v11-proposed-protocol.json")
    if read(output/"before.json")!=read(output/"after.json"):
        raise ValueError("Protected digests differ")
    n,p,decisions,inferences = verify(output,state,inventory)
    baseline = state["baselines"]
    rows = state["rows"]
    fold_order = {name:i for i,name in enumerate(design["folds"])}
    strongest = diagnostics["strongest_all_fold"]
    best = selected["best"]
    def full(name):
        return sorted((r for r in rows if r["name"]==name and r["cohort"]=="full"),
                      key=lambda r:fold_order[r["fold"]])
    def members(name):
        return [r for r in baseline if r["name"]==name and r["seed"] in SEEDS]
    lines = ["# PortfolioRL V10 ensemble policy optimization","",
             f"Matched promotion against PPO250k: **{', '.join(selected['promoted']) or 'none'}**. "
             "Preferred research references remain PPO250k overall and V8 TQC100k at its promoted budget."
             if not selected["promoted"] else f"Promoted ensemble: **{', '.join(selected['promoted'])}**.",
             "",
             f"The registered early-fold rank selected **{best}**. The descriptive all-fold Sharpe leader was **{strongest}**. "
             "Each full ensemble is one financial path per fold. Seed-aligned replications share markets and often share trained members.",
             "",
             "## Inventory and chronology","",
             "| Fold | Training dates | Evaluation dates | Sessions | Normalizer fit through |",
             "| --- | --- | --- | ---: | --- |"]
    for fold,item in inventory.items():
        f = item["training"]
        norm = read(output/item["normalizer"])
        lines.append(f"| {fold} | {f['train_first']} – {f['train_last']} | {f['eval_first']} – {f['eval_last']} | "
                     f"{f['eval_sessions']} | {norm['fit_through']} |")
    official_count = sum(len(group) for item in inventory.values() for group in item["families"].values())
    lines += ["",f"Verified {official_count} compatible checkpoints including 36 original-seed fold checkpoints and 12 additional PPO100k/TQC100k checkpoints. Each member uses the original 40 market features and ten portfolio features. Per-fold moments match the archived V2 Control normalizer. The registry includes checkpoint and normalizer digests, shape checks, action transformations, and eligibility dates. The archived and fast deterministic inference paths were checked against SB3 prediction.",
              "",
              "## Aggregation and settlement","",
              "Let w be the actual ensemble portfolio weights at the decision close, pᵢ a member’s simplex-projected target, uᵢ its positive action intensity, and αᵢ its normalized ensemble coefficient. Each member proposes the feasible close-weight allocation qᵢ = w + uᵢ(pᵢ − w). The desired mean is Σαᵢqᵢ, identical to adding the average trade delta to w. "
              "At the next open, execute once with intensity U = Σαᵢuᵢ and target P = Σαᵢuᵢpᵢ / U, when U > 0. This reproduces the weighted requested change relative to the actual opening mark before consolidated costs and cash scaling. The policy never sees next-open prices at decision time.",
              "",
              "Median aggregation projects the coordinate median of the proposed close allocations, uses the largest active member intensity, and clips the implied target to a valid simplex through Euclidean projection. Consensus scales the mean intensity by the L1 norm of the net requested delta divided by the weighted sum of member delta norms. The ratio moderates conflicting actions continuously. "
              "A zero aggregate is settled as exact Hold. The realized book uses the unchanged single-ledger long-only engine and can rebalance on consecutive sessions.",
              "",
              "## Full ensemble financial screen",""]
    table(lines,[(name,FAMILIES[name].budget,members(name)) for name in FAMILIES])
    lines.append("")
    table(lines,[(nme,"multiple",full(nme)) for nme in selected["ranked"]])
    lines += ["","## Aggregation profiles and resource requirements","",
              "| Ensemble | Method | Family weights | Actors per decision | Aggregate pretrained decisions per evaluation fold |",
              "| --- | --- | --- | ---: | ---: |"]
    for name in selected["ranked"]:
        cfg = selected["options"][name]
        w = [f"{family} {alpha:.1%}" for family,alpha in zip(cfg["families"],cfg["weights"])]
        count = 3*len(w)
        total = 3*sum(FAMILIES[f].budget for f in cfg["families"])
        lines.append(f"| {name} | {cfg['method']} | "+", ".join(w)+f" | {count} | {total:,} |")
    lines += ["","These budgets sum the original training decisions across member checkpoints. Candidate evaluations reuse those checkpoints. A full ensemble is not compute-matched to one policy.",
              "", "| Ensemble | Early Sharpe | Fold SD | Fold Sharpe Δ vs PPO250k | Seed evidence Sharpes | Gates passed vs PPO250k | vs TQC100k |",
              "| --- | ---: | ---: | --- | --- | ---: | ---: |"]
    for name in selected["ranked"]:
        g = full(name)
        sharp = [avg([r]) for r in g]
        gaps = [avg([r])-avg([x for x in members("PPO250") if x["fold"]==r["fold"]]) for r in g]
        seeds = [avg([r for r in rows if r["name"]==name and r["cohort"]==f"aligned-{seed}"]) for seed in SEEDS]
        checks = selected["checks"][name]
        lines.append(f"| {name} | {avg([r for r in g if r['fold'] in EARLY]):.3f} | {stdev(sharp):.3f} | "
                     +" / ".join(f"{x:+.3f}" for x in gaps)+" | "+" / ".join(f"{x:.3f}" for x in seeds)+
                     f" | {sum(checks['PPO250'].values())}/9 | {sum(checks['TQC100'].values())}/9 |")
    for name in dict.fromkeys((best,strongest)):
        failed = [key for key,val in selected["checks"][name]["PPO250"].items() if not val]
        lines += ["",f"{name} failed these primary gates: {', '.join(failed) or 'none'}."]
    parent = selected["adaptive_parent"]
    early_parent = avg([r for r in full(parent) if r["fold"] in EARLY])
    early_ppo = avg([r for r in members("PPO250") if r["fold"] in EARLY])
    lines += ["","Seed consistency evaluates same-seed cross-family variants or the specified two-seed leave-one-out runs for same-family candidates. The comparison does not inflate the number of distinct market periods.",
              "",f"The conditional adaptive parent was {parent} with early-fold Sharpe {early_parent:.3f} against PPO250 at {early_ppo:.3f}. "
              f"Adaptive branch: {', '.join(selected['adaptive']) if selected['adaptive'] else 'the registered improvement trigger was unmet'}."]
    extra = [(name,"extra",g) for name in ("PPO100-seeds","TQC100-seeds")
             if (g:=[r for r in rows if r["name"]==name and r["cohort"]=="extra"])]
    if extra:
        lines += ["","### Diagnostic additional seeds",""]
        table(lines,extra)
    lines += ["","## Policy diversity and learned patience","",
              "| Ensemble | Independent return correlation | Shared trade-delta correlation | Hold agreement | Active-direction agreement | Member Hold mean | Unanimous Hold | Ensemble Hold | Nonunanimous Hold | Actual no-fill | Longest Hold | Consecutive fills |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    by = defaultdict(list)
    diversity_rows,timing_rows,allocation_rows = [],[],[]
    for row in diagnostics["rows"]:
        by[row["name"]].append(row)
        for pair in row["diversity"]["pairs"]:
            diversity_rows.append({"name":row["name"],"fold":row["fold"],**pair})
        for member in row["diversity"]["members"]:
            allocation_rows.append({"name":row["name"],"fold":row["fold"],**member})
        for key,value in {"ensemble":{"metrics":row["original"]},**row["comparators"]}.items():
            timing_rows.append({"name":row["name"],"fold":row["fold"],"diagnostic":key,**fields(
                {**value["metrics"],"intensity_quantiles":value["metrics"].get("intensity_quantiles",[])}),
                **{k:v for k,v in value.items() if k!="metrics"}})
    csv_write(output/"member-diversity.csv",diversity_rows)
    csv_write(output/"member-proposals.csv",allocation_rows)
    csv_write(output/"timing-comparisons.csv",timing_rows)
    for name in selected["ranked"]:
        g = by[name]
        pairwise = [p for r in g for p in r["diversity"]["pairs"]]
        average_pair = lambda attr:mean(x[attr] for x in pairwise if x[attr] is not None)
        average_div = lambda attr:mean(x["diversity"][attr] for x in g)
        average_fin = lambda attr:mean(x["original"][attr] for x in g)
        lines.append(f"| {name} | {average_pair('independent_return_correlation'):.3f} | "
                     f"{average_pair('shared_requested_delta_correlation'):.3f} | {pct(average_pair('member_hold_agreement'))} | "
                     f"{pct(average_pair('active_direction_agreement'))} | {pct(average_div('member_hold_average'))} | "
                     f"{pct(average_div('all_member_hold'))} | {pct(average_div('ensemble_hold'))} | "
                     f"{pct(average_div('nonunanimous_exact_hold'))} | {pct(average_fin('no_fill_fraction'))} | "
                     f"{average_fin('longest_hold'):.1f} | {pct(average_fin('consecutive_rebalances'))} |")
    lines += ["","Member returns come from independent archived ledgers. Requested delta and Hold agreement are measured on the actual shared portfolio state. No-fill frequency is settlement based. A nonunanimous numerical zero is aggregation behavior; it is not attributed to member policies learning Hold.",
              "",
              "| Policy | Rising-market daily return | Rising-market cash | Falling-market daily return | Falling-market cash |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name,g in [(name,members(name)) for name in FAMILIES]+[(name,full(name)) for name in selected["ranked"]]:
        values = []
        for regime in ("rising","falling"):
            slices = [r["scores"]["1"]["regimes"][regime] for r in g]
            values.extend(mean(x[key] for x in slices if x[key] is not None) for key in ("mean_daily_return","mean_cash"))
        lines.append(f"| {name} | "+" | ".join(pct(v) for v in values)+" |")
    lines += ["","Regimes use the same trailing market-return definitions as the registered financial replay metrics.",
              "",
              "## Timing, passive references, and member ablation","",
              "| Policy | Replay | Sharpe | Net return | Turnover | Costs USD | Cash |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in selected["ranked"]:
        g = by[name]
        for label in ("ensemble",*g[0]["comparators"]):
            scores = [r["original"] if label=="ensemble" else r["comparators"][label]["metrics"] for r in g]
            a = lambda k:mean(r[k] or 0. for r in scores)
            lines.append(f"| {name} | {label} | {a('sharpe'):.3f} | {pct(a('net_return'))} | {a('turnover'):.2f}× | "
                         f"{a('costs'):.2f} | {pct(mean(r['allocation']['USD'] for r in scores))} |")
    lines += ["","Static and monthly exposure matching, risk matching, delays, and shuffles are retrospective diagnostics. The matched strategies fit their realized exposure or volatility to the ensemble replay. Differences in costs and realized exposures are included above.",
              "", "| Parent | Removed algorithm | Sharpe Δ after removal | Net return Δ | Turnover Δ |",
              "| --- | --- | ---: | ---: | ---: |"]
    for name,item in selected["ablations"].items():
        parent = full(item["parent"])
        x = full(name)
        lines.append(f"| {item['parent']} | {item['removed']} | {avg(x)-avg(parent):+.3f} | "
                     f"{(avg(x,'net_return')-avg(parent,'net_return'))*100:+.2f} pp | {avg(x,'turnover')-avg(parent,'turnover'):+.2f}× |")
    lines += ["","## Causal registered benchmarks",""]
    table(lines,[(nme,"—",[{"fold":fold,"scores":v[nme]} for fold,v in state["benchmarks"].items()])
                 for nme in next(iter(state["benchmarks"].values()))])
    lines += ["","## Runtime, verification, and V11 proposal","",
              f"V10 used archived policies with zero new training. Registered replay wall time was {selected['wall_seconds']:.2f} seconds, including pre-run hashing and inventory verification. Worker CPU for ensemble replays was {sum(r['cpu_seconds'] for r in state['runtime']):.2f} seconds. "
              f"Retrospective diagnostics took {diagnostics['wall_seconds']:.2f} wall seconds. The replay archive contains {decisions:,} ensemble decisions and accounted for {inferences:,} member inferences.",
              "",
              f"Verified {n:,} financial records and exported {p:,} paired comparisons. {read(output/'tests.json')['summary']}. "
              "V1–V9 protected artifact hashes, all three official paper ledger hashes, and both reserve digests matched. No reserve observations were loaded. All discovery and selection used previously studied development folds.",
              "",
              f"The proposed V11 primary panel contains {', '.join(x['name'] for x in protocol['candidates'])}. "
              "The primary plan uses their locked checkpoints and original seeds with no new training. It prespecifies the data eligibility checks, next-open execution, registered benchmarks, zero, standard and double costs, and a three-block consistency assessment on a single uninterrupted equity path. "
              "Prior paper warm-up may overlap the ETF reserve; the protocol records this qualification. V11 was not executed.",
              "",
              "[Policy inventory](inventory.json) · [Financial outcomes](per-fold-cost.csv) · [Paired comparisons](paired-deltas.csv) · "
              "[Diversity](member-diversity.csv) · [Timing comparisons](timing-comparisons.csv) · [Promotion checks](selection.json) · "
              "[Reserve provenance](reserve-provenance-audit.json) · [Proposed V11 protocol](v11-proposed-protocol.json)",
              ""]
    (output/"research-results.md").write_text("\n".join(lines))
    print("Verified",n,"financial records,",p,"pairs and",decisions,"ensemble decisions",flush=True)


if __name__=="__main__":
    report()

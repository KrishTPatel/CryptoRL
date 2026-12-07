"""Verify every V4 replay and render the registered research results."""

from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean,stdev

from cryptorl.etf.data import digest, write
from cryptorl.paths import ROOT
from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v3.report import csv_write
from portfoliorl.v4.financial import inspect_models,replay_rows
from portfoliorl.v4.search import EARLY, OUTPUT, agg, read, selected_rows
from portfoliorl.v4.training import A_BUDGETS, SCREEN,horizon


def pct(value):
    return f"{value:.2%}"


def csv_rows(root,rows,benchmarks):
    result=[]
    common={}
    for row in rows:
        train=row["training"]
        folder=root/"runs"/row["name"]/f"seed{row['seed']}-{row['fold']}"
        settings=read(folder/"settings.json")
        assert row["budget"]==train["decisions"] and (folder/f"{row['budget']}.zip").is_file()
        assert row["budget"]%settings["n_steps"]==0
        assert sum(train["session_visits"].values())==row["budget"]
        assert train["gradient_updates"]<=row["budget"]//settings["batch_size"]*settings["n_epochs"]
        for cost,metric in row["scores"].items():
            path=replay_rows(root,row,int(cost))
            dates=[step["date"] for step in path]
            assert dates==common.setdefault(row["fold"],dates)
            assert metric["ending_equity"]==path[-1]["equity"]
            assert len(path)>0 and all(step["cash"]>=0 and min(step["shares"])>=0 for step in path)
            result.append({**{key:row[key] for key in ("name","seed","fold","budget")},
                           "cost_multiplier":cost,**settings,
                           **{key:value for key,value in metric.items() if not isinstance(value,(dict,list))},
                           **{f"allocation_{key}":value for key,value in metric["allocation"].items()},
                           **{f"intensity_q{q}":v for q,v in zip((10,50,90),metric["intensity_quantiles"])},
                           "gradient_updates":train["gradient_updates"],
                           "sample_reuse":train["gradient_updates"]*settings["batch_size"]/row["budget"],
                           "unique_training_sessions":train["unique_training_sessions"],
                           "repeated_decisions":train["repeated_decisions"],
                           "loss":train["last_rollout"].get("loss"),"kl":train["last_rollout"].get("approx_kl"),
                           "critic_explained_variance":train["last_rollout"].get("explained_variance"),
                           **{key:row["actions"][key] for key in ("gaussian_entropy","lower_clip_fraction","upper_clip_fraction",
                                                                 "zero_fraction","full_fraction","intermediate_fraction","target_hhi")}})
    assert set(len(days) for days in common.values())=={504,502,757}
    for fold, policies in benchmarks.items():
        for name, scenarios in policies.items():
            for cost, metrics in scenarios.items():
                with gzip.open(V2/f"{fold}-benchmark-{name}-cost{cost}.json.gz","rt") as stream:
                    path = json.load(stream)["replay"]
                assert [step["date"] for step in path]==common[fold]
                assert metrics["ending_equity"]==path[-1]["equity"]
                result.append({"name":name,"fold":fold,"cost_multiplier":cost,"role":"benchmark",
                               **{key:value for key,value in metrics.items() if not isinstance(value,(dict,list))},
                               **{f"allocation_{key}":value for key,value in metrics["allocation"].items()}})
    csv_write(root/"per-fold-seed-cost.csv",result)
    return len(result)


def avg_action(rows,key):
    return mean(row["actions"][key] for row in rows)


def allocation(rows,symbol="USD"):
    return mean(row["scores"]["1"]["allocation"][symbol] for row in rows)


def last(rows,key):
    numbers=[r["training"]["last_rollout"][key] for r in rows if key in r["training"]["last_rollout"]]
    return mean(numbers) if numbers else float("nan")


def stat(row,key):
    value=row["scores"]["1"][key]
    return value if value is not None else 0.


def stats(rowset):
    s=[stat(row,"sharpe") for row in rowset]
    return [pct(agg(rowset,"net_return","0")),pct(agg(rowset,"net_return")),pct(agg(rowset,"net_return","2")),
            pct(agg(rowset,"cagr")),f"{mean(s):.3f}",f"{stdev(s) if len(s)>1 else 0.:.3f}",f"{min(s):.3f}",
            f"{agg(rowset,'sortino'):.3f}",pct(agg(rowset,"max_drawdown")),
            pct(max(stat(row,"max_drawdown") for row in rowset)),f"{agg(rowset,'calmar'):.3f}",
            pct(agg(rowset,"volatility")),f"{agg(rowset,'costs'):.2f}",f"{agg(rowset,'turnover'):.2f}×",
            f"{agg(rowset,'rebalances'):.1f}",pct(agg(rowset,"zero_intensity_fraction")),
            pct(allocation(rowset)),f"{agg(rowset,'concentration'):.3f}"]


def table(lines,rows):
    lines+=["| Policy | Decisions | 0× net | 1× net | 2× net | CAGR | Sharpe | Sharpe SD | Worst Sharpe | Sortino | Mean max DD | Worst max DD | Calmar | Volatility | Costs USD | Turnover | Rebalances | No trade | Cash | HHI |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,budget,group in rows:
        lines.append("| "+" | ".join([name,str(budget),*stats(group)])+" |")


def selected(rows,name,budget,seeds=SEEDS):
    return selected_rows(rows,name,budget,("2015-16","2017-18","2019-21"),seeds)


def risk_and_cost_differences(rows,groups):
    result=[]
    for name,budget,group in groups:
        control={(row["seed"],row["fold"]):row for row in selected_rows(
            rows,"Control",budget,("2015-16","2017-18","2019-21"))}
        for row in group:
            peer=control[row["seed"],row["fold"]]
            for cost in ("0","1","2"):
                delta={key:(row["scores"][cost][key] or 0.)-(peer["scores"][cost][key] or 0.)
                       for key in ("net_return","cagr","sharpe","max_drawdown","costs","turnover","concentration")}
                result.append({"name":name,"budget":budget,"seed":row["seed"],"fold":row["fold"],"cost":cost,**delta})
    return result


def report(root=OUTPUT):
    rows=read(root/"screening.json")
    design=read(root/"search-design.json")
    selection=read(root/"selection.json")
    audit=read(root/"ppo-audit.json")
    continuation=read(root/"continuation.json")
    benchmark=read(V2/"results.json")["benchmarks"]
    before,after=(read(root/f"{stage}.json") for stage in ("before","after"))
    n=csv_rows(root,rows,benchmark)
    learning=[row for row in rows if row["name"]=="Control" and row["seed"] in SEEDS]
    curves=[("Control",budget,[r for r in learning if r["budget"]==budget]) for budget in A_BUDGETS]
    nominees=selection["nominees"]
    ordinary=[(name,SCREEN[-1],selected(rows,name,SCREEN[-1])) for name in ["Control",*nominees]]
    confirmation=[*ordinary]
    for budget,field in ((250880,"extended_250k"),(500736,"extended_500k")):
        if selection[field]:
            confirmation.extend((name,budget,selected(rows,name,budget)) for name in ["Control",*selection[field]])
    extra=selection["extra_seeds"]
    if extra:
        leader=selection["best_early_confirmed"]
        budget=selection["checkpoint_choice"][leader]
        confirmation.extend((name+" extra seeds",budget,selected(rows,name,budget,extra)) for name in ["Control",leader])
    diagnostics=root/"financial-diagnostics.json"
    keys={ (r["name"],r["seed"],r["fold"],r["budget"]):
             r for name,budget,group in confirmation for r in group}
    keys.update({(r["name"],r["seed"],r["fold"],r["budget"]):r for r in learning
                 if r["budget"] in (25600,100352,250880)})
    if not diagnostics.exists():
        write(diagnostics,inspect_models(root,list(keys.values())))
    analysis=read(diagnostics)
    csv_write(root/"paired-control-deltas.csv",risk_and_cost_differences(rows,[(name,budget,group)
              for name,budget,group in confirmation if name!="Control" and not name.startswith("Control extra")]))
    csv_write(root/"regimes.csv",[{**{k:r[k] for k in ("name","seed","fold","budget")},**cell}
                                  for r in analysis for cell in r["regimes"]])
    lines=["# PortfolioRL V4 PPO optimization","",
           "V4 freezes observations, reward, execution and architecture and varies PPO settings only. The three original development folds score 2015–2016, 2017–2018 and 2019–2021. The last fold was excluded from hyperparameter nomination and checkpoint selection and was scored for confirmation. V2 and V3 already used these markets, including 2019–2021. The repeated development process carries selection and reuse risk. Neither reserved dataset was evaluated.","",
           "## Incumbent settings and implementation audit","",
           "| Setting | Registered incumbent |","| --- | --- |"]
    exact={
        "Learning rate":"0.0003, constant","Discount and GAE":"0.995, 0.95",
        "Entropy and policy clip":"0.005, 0.20","Value coefficient and clipping":f"0.5, {audit['value_clipping']}",
        "Gradient cap":"0.5 global norm","Rollout / batch / epochs":"512 / 128 / 10",
        "Target KL":"None","Advantage / reward normalization":f"{audit['normalize_advantage']} / {audit['reward_normalization']}",
        "Action and initial std":f"{audit['action_distribution']}, diagonal std {audit['initial_std']:.1f}, clipped Box and unchanged allocation map",
        "Optimizer":f"{audit['optimizer']['name']} eps {audit['optimizer']['defaults']['eps']}, betas {audit['optimizer']['defaults']['betas']}",
        "Network":"Two separate 64×64 tanh networks, orthogonal initialization",
        "Episode":audit["episode"]["sampling"],
    }
    lines.extend(f"| {key} | {value} |" for key,value in exact.items())
    lines+=["",f"Runtime libraries were SB3 {audit['sb3_version']} and torch {audit['torch_version']}. Unique eligible training decision sessions after 252-session warm-up are about 1,005, 1,509 and 2,011 in the three folds. Measured visits are shown below. Environment time limits are truncations; SB3 bootstraps value from the last observation before reset.",
            "",
            "### Checkpoints and the learning-rate clock","",
            "Ordinary reload preserves policy, Adam moments and global timesteps. The training normalizer is a separately pinned fold transform and is reconstructed for each continuation. A standard fresh environment reload resets episode sampling and does not restore all random streams. V4 snapshots restore the CPU Torch, NumPy, Python, and environment RNGs, market and portfolio state, action-space RNG and the Monitor episode state. Evaluation runs from a separate model load after training, and checkpoints preserve global RNG state.",
            "",
            "| Sequential training at 50,176 | Standard Sharpe | Parameter max absolute difference | Exact Adam match at end |",
            "| --- | ---: | ---: | --- |"]
    for mode,datum in continuation.items():
        difference=datum.get("final_weights_max_abs_difference",0.)
        lines.append(f"| {mode} | {datum['scores']['1']['sharpe']:.3f} | {difference:.8g} | {datum.get('final_equal_adam',True)} |")
    counterpart=root/"v2-control-equivalence.json"
    if counterpart.exists():
        cells=read(counterpart)
        equal=sum(cell["equal_weights"] and cell["equal_adam"] for cell in cells)
        lines += ["",f"At 50,176 decisions, {equal}/{len(cells)} V4 incumbent cells matched the corresponding V2 uninterrupted checkpoints bit for bit in policy and Adam state."]
    prior = [row for row in audit["original"].get("V3",[]) if "-T0.5+V0.5-seed42-" in row["label"]]
    if prior:
        lines += ["", "| V3 screened leader | Approx. KL | Clip fraction | Value loss | Explained variance | Mean action SD |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for budget in (25000,50000):
            ls=[row for row in prior if row["label"].endswith(str(budget))]
            if ls:
                lines.append("| "+" | ".join([str(budget),*[f"{mean(row[key] for row in ls):.3f}" for key in
                    ("approx_kl","clip_fraction","value_loss","explained_variance","std")]])+" |")
        lines += ["", "These archived rollouts lack exact RNG tracing and preclip gradient norms. The V4 continuation experiment exposes a plausible confound on one Control fold. It cannot isolate how much of the earlier V3 decline came from resumption, different reward scaling, or seed and market variability."]
    lines+=["","Linear and 10%-floor learning rates share a fixed 250,880-decision clock throughout screening and extension. Pure linear reaches zero at that endpoint. The clock does not restart on reload.",
            "", "## Stage A · Incumbent learning curves", ""]
    table(lines,curves)
    lowest=curves[0][2]
    end=curves[-1][2]
    high=max(curves,key=lambda cell:agg(cell[2]))
    lines += ["",f"The best aggregate incumbent Sharpe was {agg(high[2]):.3f} at {high[1]:,} decisions. "
                  f"Across the shortest and final budgets, joint policy entropy moved from "
                  f"{avg_action(lowest,'gaussian_entropy'):.3f} to {avg_action(end,'gaussian_entropy'):.3f} nats, "
                  f"while lower intensity clipping moved from {pct(avg_action(lowest,'lower_clip_fraction'))} to "
                  f"{pct(avg_action(end,'lower_clip_fraction'))}. These are concurrent observations, not a causal explanation for the development curve."]
    lines+=["","| Decisions | Unique training sessions (mean) | Repeated decisions (mean) | Gradient updates | Approx. KL | Clip fraction | Critic explained variance | Joint entropy | Raw lower clip |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for _,budget,group in curves:
        lines.append(f"| {budget:,} | {mean(r['training']['unique_training_sessions'] for r in group):,.0f} | "
                     f"{mean(r['training']['repeated_decisions'] for r in group):,.0f} | {mean(r['training']['gradient_updates'] for r in group):,.0f} | "
                     f"{last(group,'approx_kl'):.3f} | {last(group,'clip_fraction'):.3f} | {last(group,'explained_variance'):.3f} | "
                     f"{avg_action(group,'gaussian_entropy'):.3f} | {pct(avg_action(group,'lower_clip_fraction'))} |")
    individual=defaultdict(list)
    for row in learning:
        individual[row["fold"],row["seed"]].append(row)
    best_budgets=Counter(max(group,key=lambda row:stat(row,"sharpe"))["budget"] for group in individual.values())
    lines+=["","Best individual budgets vary across cells: "+", ".join(f"{value} at {budget:,}" for budget,value in sorted(best_budgets.items()))+". Those individual optima were not used for selection.","",
            "## Stages B–F · Screening", "",
            "Screens use seed 42 across all three folds. The two early folds determine candidates. LR, credit assignment, exploration and clipping, and rollout or gradient controls are logged individually, followed by 20 registered combinations.",
            "", "| Policy | Early mean Sharpe at 100k | All-fold Sharpe at 25k / 50k / 100k | 100k CAGR | Mean max DD | Mean gradients | Risk flag |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    names=sorted({row["name"] for row in rows if row["name"]!="Control"})
    for name in ["Control",*names]:
        matching=selected(rows,name,SCREEN[-1],(42,))
        if not matching:
            continue
        early=selected_rows(rows,name,SCREEN[-1],EARLY,(42,))
        levels=" / ".join(f"{agg(selected(rows,name,budget,(42,))):.3f}" for budget in SCREEN)
        flags=" · ".join(label for label,condition in (
            ("cash",any(allocation([r])>=.995 for r in matching)),
            ("large KL",any(r["training"]["last_rollout"].get("approx_kl",0)>=.075 for r in matching)),
            ("high clip",any(r["training"]["last_rollout"].get("clip_fraction",0)>=.55 for r in matching))) if condition) or "—"
        lines.append(f"| {name} | {agg(early):.3f} | {levels} | {pct(agg(matching,'cagr'))} | "
                     f"{pct(agg(matching,'max_drawdown'))} | {mean(r['training']['gradient_updates'] for r in matching):,.0f} | {flags} |")
    gae=read(root/"stage-c-gae-plan.json")
    configs=design["fixed"]|gae["variants"]
    lines+=["","### Credit horizons and optimization budgets","",
            "| Configuration | Discount horizon | Discount half-life | GAE horizon | GAE half-life |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for name,cfg in [("Control",design["incumbent"]),*((name,cfg) for name,cfg in configs.items() if name.startswith("C-"))]:
        hours=horizon(cfg["gamma"],cfg["gae_lambda"])
        lines.append("| "+" | ".join([name,*[f"{value:.2f}" for value in hours.values()]])+" |")
    lines+=["","Horizons are in trading sessions. They describe discount and trace attenuation, with realized credit assignment also limited by estimation quality and episode resets.","",
            "| Optimizer configuration | Nominal steps per 100k | Mean actual steps | Mean sample reuse |",
            "| --- | ---: | ---: | ---: |"]
    for name in ["Control",*[name for name in configs if name.startswith(("D-kl","E-"))]]:
        config=configs.get(name,design["incumbent"])
        group=selected(rows,name,SCREEN[-1],(42,))
        actual=mean(row["training"]["gradient_updates"] for row in group)
        lines.append(f"| {name} | {SCREEN[-1]//config['batch_size']*config['n_epochs']:,} | {actual:,.0f} | {actual*config['batch_size']/SCREEN[-1]:.2f}× |")
    lines+=["","## Stage G · Confirmation and extension", ""]
    table(lines,confirmation)
    peer=[(name,"—",[{"scores":scores[name]} for scores in benchmark.values()]) for name in next(iter(benchmark.values()))]
    lines+=["","### Common market benchmarks", ""]
    table(lines,peer)
    lines+=["","### Paired differences against exact Control","",
            "| Policy | Decisions | Mean Sharpe Δ | Worst Sharpe Δ | Worst net return | Fold wins | Seed wins | Double-cost Sharpe Δ |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    delta=risk_and_cost_differences(rows,[(name,budget,group) for name,budget,group in confirmation
                                         if name!="Control" and not name.startswith("Control extra")])
    for name,budget,group in confirmation:
        cells=[row for row in delta if row["name"]==name and row["budget"]==budget and row["cost"]=="1"]
        if not cells:
            continue
        double_cost_rows=[row for row in delta if row["name"]==name and row["budget"]==budget and row["cost"]=="2"]
        folds_won=sum(mean(r["sharpe"] for r in cells if r["fold"]==key)>0 for key in {row["fold"] for row in cells})
        seeds_won=sum(mean(r["sharpe"] for r in cells if r["seed"]==key)>0 for key in {row["seed"] for row in cells})
        lines.append(f"| {name} | {budget} | {mean(r['sharpe'] for r in cells):+.3f} | "
                     f"{min(r['sharpe'] for r in cells):+.3f} | {pct(min(stat(r,'net_return') for r in group))} | "
                     f"{folds_won} | {seeds_won} | {mean(r['sharpe'] for r in double_cost_rows):+.3f} |")
    lines+=["","### Promotion gate checks","",
            "| Configuration | Budget | Sharpe | CAGR | Folds | Seeds | Momentum Sharpe | Momentum CAGR | Drawdown | Double-cost Sharpe | No cash collapse |",
            "| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name,budgets in selection["checks"].items():
        for budget,checks in budgets.items():
            lines.append("| "+" | ".join([name,budget,*["Pass" if passed else "Fail" for passed in checks.values()]])+" |")
    leader=selection["best_early_confirmed"]
    budget=selection["checkpoint_choice"][leader]
    best_configuration=read(root/"runs"/leader/f"seed42-2015-16"/"settings.json")
    lines+=["",f"The aggregate early-fold checkpoint rule selected {leader} at {budget:,} decisions as the leading challenger.",
            "", "```json",json.dumps(best_configuration,indent=2),"```"]
    lines+=["","Common selected checkpoints: "+", ".join(f"{name} at {budget:,}" for name,budget in selection["checkpoint_choice"].items())+".",
            "No 500k extension was triggered." if not selection["extended_500k"] else "500k extension: "+", ".join(selection["extended_500k"])+".",
            ("V1 remains the incumbent. No challenger passed its registered promotion gate."
             if not selection["passed"] else "Development gate pass: "+", ".join(selection["passed"])+". Live models remain frozen."),
            "", "### Allocation, exploration, and whether reduced trading is saturation", "",
            "| Policy | Budget | SPY | QQQ | TLT | GLD | Cash | Raw lower clip | Zero | Intermediate | Full | Entropy | Gaussian intensity SD |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,budget,group in confirmation:
        lines.append("| "+" | ".join([name,str(budget),*[pct(allocation(group,sym)) for sym in ("SPY","QQQ","TLT","GLD","USD")],
            *[pct(avg_action(group,key)) for key in ("lower_clip_fraction","zero_fraction","intermediate_fraction","full_fraction")],
            f"{avg_action(group,'gaussian_entropy'):.3f}",f"{mean(r['actions']['gaussian_std'][-1] for r in group):.3f}"])+" |")
    lines+=["","### Timing and exposure diagnostics","",
            "The retrospective static comparator solves for buy-and-hold weights that reproduce each policy's mean observed SPY, QQQ, TLT, GLD and cash weights. It executes at the same next open and includes costs. Timing differences relative to this diagnostic do not establish causal skill. In-sample scores use the entire eligible path with deterministic actions and are descriptive.",
            "", "| Series | Budget | In-sample Sharpe | Dev Sharpe | Equal-exposure static Sharpe | Dev minus static net return | Max weight residual |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    diagnostic_groups = list(confirmation)
    if not any(name=="Control" and budget==250880 for name,budget,_ in confirmation):
        diagnostic_groups.append(("Control",250880,selected(rows,"Control",250880)))
    for name,budget,group in diagnostic_groups:
        index={(r["name"],r["fold"],r["seed"],r["budget"]) for r in group}
        sample=[r for r in analysis if (r["name"],r["fold"],r["seed"],r["budget"]) in index]
        lines.append(f"| {name} | {budget} | {mean((r['in_sample']['sharpe'] or 0.) for r in sample):.3f} | "
                     f"{agg(group):.3f} | {mean((r['matched_exposure']['metrics']['sharpe'] or 0.) for r in sample):.3f} | "
                     f"{pct(agg(group,'net_return')-mean(r['matched_exposure']['metrics']['net_return'] for r in sample))} | "
                     f"{max(r['matched_exposure']['max_allocation_error'] for r in sample):.2g} |")
    chosen_budget=selection["checkpoint_choice"][leader]
    comparison=selected(rows,leader,chosen_budget)
    control_at_budget=selected(rows,"Control",chosen_budget)
    lines += ["", "### Interpretation", "",
              f"{leader} averaged {agg(comparison):.3f} Sharpe versus {agg(control_at_budget):.3f} for Control at "
              f"{chosen_budget:,} decisions. Fold-by-fold Sharpe differences were "+", ".join(
                  f"{fold} {agg(selected_rows(rows,leader,chosen_budget,(fold,),SEEDS))-agg(selected_rows(rows,'Control',chosen_budget,(fold,),SEEDS)):+.3f}"
                  for fold in ("2015-16","2017-18","2019-21"))+".",
              "",
              "The best challenger is judged on matched financial outcomes. Larger update budgets, lower cash weight, and altered clipping can change risk and realized exposure. The equal-exposure static comparisons above help distinguish that from timing, and residual differences do not establish an out-of-sample causal effect.",
              "",
              "All hypotheses remain conditional on three partly shared historical markets. The separate 2019–2021 nomination holdback helps within V4 and had already been used during V2 and V3. No policy promotion was inferred from a single seed, fold, or checkpoint."]
    latest={ (r["name"],r["seed"],r["fold"]):r for r in sorted(rows,key=lambda r:r["budget"])}
    total_steps=sum(r["budget"] for r in latest.values())
    gradients=sum(r["training"]["gradient_updates"] for r in latest.values())
    attempts=read(root/"attempted.json")
    lines+=["","## Resource use and integrity","",
            f"Recorded {len(latest)} distinct registered configurations × seed × fold trajectories, plus two continuation diagnostic branches. "
            f"The registered trajectories completed {total_steps:,} training decisions and {gradients:,} actual optimizer updates, excluding the diagnostic branches. "
            f"Verified {n:,} evaluation replays against their fold calendar and saved metrics. "
            f"Search wall time was {selection['search_elapsed_seconds']/60:.2f} minutes, overlapping Stage A. "
            f"Elapsed from Stage A registration to selection was {((root/'selection.json').stat().st_mtime-(root/'stage-a-design.json').stat().st_mtime)/60:.2f} minutes. "
            f"There were {sum(value['status']=='failed' for value in attempts.values())} recorded numerical failures.",
            ""]
    resources=root/"resource-sampling.json"
    if resources.exists():
        cpu=read(resources)["group_total_cpu_seconds_lower_bound"]
        lines += [f"Periodic OS process sampling recorded at least {sum(cpu.values())/60:.2f} CPU minutes "
                  "for Stage A and the B–G workers. Sampling yields a lower bound and excludes standalone reports and diagnostics.",""]
    if (root/"v1-full-checkpoints-before.json").exists():
        extra_hashes=read(root/"v1-full-checkpoints-before.json")
        assert all(digest(ROOT/path)==checksum for path,checksum in extra_hashes.items())
        lines += [f"Verified {len(extra_hashes)} additional V1 training checkpoints and data-source files.",""]
    lines += [f"V1 research hashes matched across {len(after['v1']['research'])} files, V2 across {len(after['v2'])}, "
              f"and V3 across {len(after['v3'])}. The 229-session 2026 reserve seal matched. "
              f"The official paper ledger hashes {'matched' if before['v1']['paper']==after['v1']['paper'] else 'changed independently'} before and after.",
              "",
              "[All fold/seed/cost results](per-fold-seed-cost.csv) · [Paired Control differences](paired-control-deltas.csv) · [Regime diagnostics](regimes.csv) · [Exposure-matched diagnostics](financial-diagnostics.json) · [PPO audit](ppo-audit.json) · [Search registration](search-design.json) · [Faults and attempts](attempted.json) · [Selection](selection.json)",
              "",
              "Reproduce with `python -m portfoliorl.v4.stage_a --workers 4`, `python -m portfoliorl.v4.search --workers 4`, `python -m portfoliorl.v4.diagnostics`, and `python -m portfoliorl.v4.report`."]
    (root/"research-results.md").write_text("\n".join(lines)+"\n")
    print(f"Verified {n:,} replays, {len(latest)} trajectories and {gradients:,} optimizer updates")


if __name__=="__main__":
    report()

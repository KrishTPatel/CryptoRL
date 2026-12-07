"""Export V6 verification, financial results, and architecture evidence."""

from collections import defaultdict
import gzip
import json
from statistics import mean,stdev

from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v3.report import csv_write
from portfoliorl.v4.search import EARLY,EXTRA_SEEDS,agg,selected_rows
from portfoliorl.v4.stage_a import OUTPUT as V4
from portfoliorl.v5.timing import rows_from
from portfoliorl.v6.study import OUTPUT,MID,NAMES,read
from portfoliorl.v6.training import BUDGETS,LONG


def pct(value):
    return f"{value:.2%}"


def table(lines,entries):
    lines+=["| Policy | Decisions | Cells | 0× net | 1× net | 2× net | CAGR | Sharpe | Sharpe SD | Worst-fold Sharpe | Sortino | Max DD | Calmar | Volatility | Costs USD | Turnover | Rebalances | No trade | Cash | HHI |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,budget,group in entries:
        sharp=[row["scores"]["1"]["sharpe"] or 0. for row in group]
        means=lambda metric:agg(group,metric)
        worst=min(agg([row for row in group if row["fold"]==fold]) for fold in {row["fold"] for row in group})
        values=[name,str(budget),str(len(group)),*[pct(agg(group,"net_return",str(cost))) for cost in range(3)],
                pct(means("cagr")),f"{mean(sharp):.3f}",f"{stdev(sharp) if len(sharp)>1 else 0.:.3f}",
                f"{worst:.3f}",f"{means('sortino'):.3f}",pct(means("max_drawdown")),f"{means('calmar'):.3f}",
                pct(means("volatility")),f"{means('costs'):.2f}",f"{means('turnover'):.2f}×",
                f"{means('rebalances'):.1f}",pct(means("zero_intensity_fraction")),
                pct(mean(row["scores"]["1"]["allocation"]["USD"] for row in group)),f"{means('concentration'):.3f}"]
        lines.append("| "+" | ".join(values)+" |")


def export(output,rows,audit,benchmarks,analysis):
    observed={}
    market={}
    records=[]
    for row in rows:
        source=V4 if row.get("source")=="v4" else output
        common={key:row[key] for key in ("name","seed","fold","budget")}
        for cost,spec in row["scores"].items():
            folder,replay=rows_from(source,row,int(cost))
            assert (folder/f"{row['budget']}.zip").is_file()
            assert spec==replay["metrics"]
            path=replay["replay"]
            dates=[step["date"] for step in path]
            assert dates==market.setdefault(row["fold"],dates)
            assert spec["ending_equity"]==path[-1]["equity"]
            assert all(item["cash"]>=0 and min(item["shares"])>=0 for item in path)
            observed[row["name"],row["seed"],row["fold"],row["budget"],cost]=spec
            records.append({**common,"cost_multiplier":cost,**row.get("parameters",audit["counts"]),
                            **{key:value for key,value in spec.items() if not isinstance(value,(dict,list))},
                            **{f"weight_{key}":value for key,value in spec["allocation"].items()},
                            **{f"intensity_{q}":v for q,v in zip(("p10","p50","p90"),spec["intensity_quantiles"])},
                            "gradient_updates":row["training"]["gradient_updates"],
                            "unique_training_sessions":row["training"]["unique_training_sessions"],
                            "repeated_decisions":row["training"]["repeated_decisions"],
                            **{f"ppo_{key}":value for key,value in row["training"]["last_rollout"].items()
                               if isinstance(value,(int,float))}})
    for fold,policies in benchmarks.items():
        for name,scenarios in policies.items():
            for cost,spec in scenarios.items():
                with gzip.open(V2/f"{fold}-benchmark-{name}-cost{cost}.json.gz","rt") as stream:
                    path=json.load(stream)["replay"]
                assert [step["date"] for step in path]==market[fold]
                records.append({"name":name,"fold":fold,"cost_multiplier":cost,"role":"benchmark",
                                **{key:value for key,value in spec.items() if not isinstance(value,(dict,list))},
                                **{f"weight_{key}":value for key,value in spec["allocation"].items()}})
    csv_write(output/"per-fold-seed-cost.csv",records)
    pairs=[]
    for (name,seed,fold,budget,cost),spec in observed.items():
        peer=observed.get(("Control",seed,fold,budget,cost))
        if name!="Control" and peer is not None:
            pairs.append({"name":name,"seed":seed,"fold":fold,"budget":budget,"cost_multiplier":cost,
                         **{key:(spec[key] or 0.)-(peer[key] or 0.) for key in
                            ("net_return","cagr","sharpe","max_drawdown","costs","turnover","volatility")}})
    csv_write(output/"paired-deltas.csv",pairs)
    comparison=[]
    for row in analysis:
        cell={key:row[key] for key in ("name","seed","fold","budget")}
        for key,value in {"model":{"metrics":row["original"]},
                          "in-sample":{"metrics":row["in_sample"]},**row.get("timing",{})}.items():
            m=value["metrics"]
            comparison.append({**cell,"comparison":key,**{k:v for k,v in m.items() if not isinstance(v,(dict,list))},
                               **{f"weight_{k}":v for k,v in m["allocation"].items()},
                               **{k:v for k,v in value.items() if k!="metrics"}})
        if "same_state_daily_reset" in row:
            comparison.append({**cell,"comparison":"same-state daily reset",**row["same_state_daily_reset"]})
        for entry in row.get("memory",[]):
            m=entry["scores"]
            comparison.append({**cell,"comparison":f"reset every {entry['days']}","net_return":m["net_return"],
                               "sharpe":m["sharpe"],"turnover":m["turnover"],"max_drawdown":m["max_drawdown"],
                               "rebalances":m["rebalances"],"action_l1_mean":entry["action_l1_mean"],
                               "exact_hold_flip":entry["sign_gate_flip"],
                               **{f"weight_{k}":v for k,v in m["allocation"].items()}})
    csv_write(output/"diagnostic-comparisons.csv",comparison)
    return len(records),len(pairs)


def report(output=OUTPUT):
    state=read(output/"results.json")
    matched=read(output/"parameter-matches.json")
    rows=state["rows"]+matched["rows"]
    design=read(output/"design.json")
    audit=read(output/"architecture-audit.json")
    decision=read(output/"selection.json")
    analysis=read(output/"diagnostics.json")
    baseline=read(V2/"results.json")["benchmarks"]
    before,after=(read(output/f"{time}.json") for time in ("before","after"))
    assert before==after
    n,p=export(output,rows,audit,baseline,analysis)
    group=lambda name,budget=MID,seeds=SEEDS,folds=NAMES:selected_rows(rows,name,budget,folds,seeds)
    summaries=[("Control",MID,group("Control"))]
    for name in decision["confirmed"]:
        summaries.append((name,MID,group(name)))
        if name in decision["extended"]:
            summaries.append((name,LONG,group(name,LONG)))
    summaries.append(("Control",LONG,group("Control",LONG)))
    lines=["# PortfolioRL V6 architecture study","",
           "V1 reward, 50-input observations, action map, 252-decision episodes, daily next-open execution, development calendars, and all prior promotion gates are fixed. LSTM minibatches use sb3-contrib chronological sequence handling with padding masks and time-limit bootstrapping. Separate actor/critic LSTMs use independent hidden and cell states. No test prices were opened. The 2022–2025 V1 test is already consumed and remained outside V6.",
           "", "The 2015–2018 folds choose the shortlist. 2019–2021 is excluded from V6 nomination and checkpoint choice, with prior V2–V5 exposure duly noted. The extra 2013–2014 chronological probe, when run, trains only on 2010–2012. Earlier experiments used that market period for training, so it is retrospective stress evidence. No genuinely fresh independent pre-2022 market history was identified.",
           "", "## Incumbent architecture audit","",
           f"The verified frozen checkpoint has {audit['counts']['total']:,} parameters. Actor parameters number {audit['counts']['actor']:,}, critic parameters {audit['counts']['critic']:,}, and log standard deviations {audit['counts']['distribution']}. "
           "The shared extractor is a parameter-free identity flattening step. The actor and critic each have two separate 64-unit tanh layers. A six-dimensional diagonal Gaussian uses an initial log standard deviation of zero. Internal linear layers use orthogonal initialization. The optimizer is Adam at 0.0003 (constant), betas 0.9/0.999 and epsilon 1e-5.",
           "",
           "The four ten-feature asset blocks retain the registered order SPY, QQQ, TLT and GLD, and use training-only z-scores. The ten original portfolio state values remain in their V1 units. The first three development folds have roughly 1,005, 1,509 and 2,011 eligible training sessions after warm-up, far fewer than the number of repeated rollout decisions.",
           "", "| Fold · seed 42, 250k | Actor last-layer tanh | Critic last-layer tanh | Actor highly correlated neuron pairs | Critic discounted replay correlation |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for row in audit["dev_probes"]:
        actor=row["activations"]["actor"][-1]
        critic=row["activations"]["critic"][-1]
        lines.append(f"| {row['fold']} | {pct(actor['fraction_abs_above_095'])} | {pct(critic['fraction_abs_above_095'])} | "
                     f"{pct(actor['correlation_abs_above_09'])} | {row['critic_replay_correlation']:.3f} |")
    lines += ["","Tanh saturation uses |activation| > 0.95 and correlated pairs use |r| > 0.90. Prediction diagnostics compare the training critic to discounted rewards realized on a finite deterministic replay. This changes the reward-to-go distribution relative to stochastic training. Input interventions zero each asset's standardized signal block and measure changes while holding the recorded portfolio state fixed.",
              "", "## Architecture grid and measured capacity", "",
              "| Name | Hidden actor/critic widths | Encoder | LSTM width | Total | Actor | Critic | Shared trainable | Pilot wall s |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    configs=design["grid"]|{name:value["profile"] for name,value in read(output/"parameter-match-plan.json").items()}
    configs|={name:value["config"] for name,value in read(output/"regularization-plan.json").items()}
    pilot=defaultdict(list)
    for entry in state["runtime"]:
        if entry["stage"]=="A pilot":
            pilot[entry["name"]].append(entry)
    for name,cfg in configs.items():
        parameters=next((row["parameters"] for row in rows if row["name"]==name and "parameters" in row),
                        audit["counts"] if name=="Control" else None)
        if parameters is None:
            lines.append(f"| {name} | — | rejected or unavailable | — | — | — | — | — | — |")
            continue
        seconds=f"{pilot[name][0]['wall_seconds']:.2f}" if pilot[name] else "—"
        lines.append(f"| {name} | {cfg['hidden']} | {cfg['kind']} | {cfg['lstm']} | "
                     f"{parameters['total']:,} | {parameters['actor']:,} | {parameters['critic']:,} | "
                     f"{parameters['shared']:,} | {seconds} |")
    lines += ["", "Shared encoders apply one 10→d tanh transform to all four asset slots. Independent16 applies separate weights. Every encoder keeps ordered embeddings and the unchanged portfolio suffix. Pooled16 appends the mean embedding. Attention16 applies two-head residual self-attention to four labeled slots, with zero dropout; it is close in parameter count to Pooled16. LSTM agents feed the original observations to separate recurrent modules before two 32-unit tanh heads. Recurrent matrices use the library’s native LSTM initialization; the standard head initialization is retained. Matched feedforward widths are derived only from parameter counts and excluded from selection. All methods retain the same Gaussian action likelihood and settlement.",
              "", "Regularization uses coupled Adam L2 with two strengths for each parent. Noise and dropout were omitted to preserve the input and rollout likelihood mapping.",
              "", "## Seed-42 screening and pilots", ""]
    screening=[(name,budget,group(name,budget,(42,))) for name in design["grid"] for budget in BUDGETS
               if group(name,budget,(42,))]
    table(lines,screening)
    lines+=["","## Multi-seed confirmation and later budgets",""]
    table(lines,summaries)
    lines+=["","### Matched checkpoint progression",""]
    table(lines,[(name,budget,group(name,budget)) for name in ("Control",*decision["confirmed"])
                 for budget in BUDGETS])
    lines+=["","| Policy at 100,352 | Mean Sharpe by seed (42 / 123 / 456) | Seed SD | Fold SD |",
            "| --- | --- | ---: | ---: |"]
    for name in ("Control",*decision["confirmed"]):
        seeds=[agg(group(name,MID,(seed,))) for seed in SEEDS]
        folds=[agg(group(name,MID,SEEDS,(fold,))) for fold in NAMES]
        lines.append(f"| {name} | "+" / ".join(f"{v:.3f}" for v in seeds)+
                     f" | {stdev(seeds):.3f} | {stdev(folds):.3f} |")
    lines+=["","Aggregate validation result · "+("promoted in research only "+", ".join(decision["promoted"])
             if decision["promoted"] else "V1 at 250,880 remains the research incumbent."),
            "", "| Candidate | Chosen budget | Gate checks at tested budgets |",
            "| --- | ---: | --- |"]
    for name in decision["confirmed"]:
        checks="; ".join(f"{budget}: "+", ".join(f"{item} {'pass' if ok else 'fail'}"
                                                 for item,ok in gate.items())
                         for budget,gate in decision["checks"][name].items())
        lines.append(f"| {name} | {decision['chosen'][name]} | {checks} |")
    if decision["leader"]:
        name=decision["leader"]
        budget=decision["chosen"][name]
        lines+=["",f"Early-fold leader {name} at {budget:,} had full development Sharpe {agg(group(name,budget)):.3f}; "
                    f"matched Control was {agg(group('Control',budget)):.3f}. "
                    "Fold differences: "+", ".join(
                        f"{fold} {agg(group(name,budget,SEEDS,(fold,)))-agg(group('Control',budget,SEEDS,(fold,))):+.3f}"
                        for fold in NAMES)+".",
                "", "### Earlier chronological stress and extra seeds",""]
        extra=[(n,MID,group(n,MID,SEEDS,("2013-14",))) for n in ("Control",name)
               if group(n,MID,SEEDS,("2013-14",))]
        extra.extend((n+" extra seeds",MID,group(n,MID,EXTRA_SEEDS)) for n in ("Control",name)
                     if decision["extra"] and group(n,MID,EXTRA_SEEDS))
        if extra:
            table(lines,extra)
        else:
            lines+=["The conditional stress or extra-seed gates did not run."]
    lines+=["","## Regularization, capacity match and recurrent memory",""]
    add_names=[name for name in configs if name.startswith("Matched-") or "-l2-" in name]
    table(lines,[(name,MID,group(name,MID,(42,))) for name in add_names if group(name,MID,(42,))])
    regularization=read(output/"regularization-plan.json")
    lines+=["","| L2 configuration | Parent | Seed-42 Sharpe Δ | Worst-fold Sharpe Δ | In-sample minus dev Sharpe gap Δ | Lower signal clipping | Upper signal clipping |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name,item in regularization.items():
        parent=item["parent"]
        candidate=group(name,MID,(42,))
        peer=group(parent,MID,(42,))
        if not candidate or not peer:
            continue
        def gap(key):
            data=[r for r in analysis if r["name"]==key and r["seed"]==42 and r["budget"]==MID]
            return mean((r["in_sample"]["sharpe"] or 0.)-(r["original"]["sharpe"] or 0.) for r in data)
        worst=lambda rows:min(r["scores"]["1"]["sharpe"] or 0. for r in rows)
        def clip(rows,which):
            return mean(r["scores"]["1"][f"{which}_signal_clip_count"]/len_path(r) for r in rows)
        def len_path(row):
            source=V4 if row.get("source")=="v4" else output
            return len(rows_from(source,row)[1]["replay"])
        clipping=[f"{pct(clip(candidate,side))} vs {pct(clip(peer,side))}"
                  if all(f"{side}_signal_clip_count" in row["scores"]["1"] for row in candidate+peer) else "—"
                  for side in ("lower","upper")]
        lines.append(f"| {name} | {parent} | {agg(candidate)-agg(peer):+.3f} | "
                     f"{worst(candidate)-worst(peer):+.3f} | {gap(name)-gap(parent):+.3f} | "
                     +" | ".join(clipping)+" |")
    scale_file=output/"l2-scale-audit.json"
    if scale_file.exists():
        scale=read(scale_file)
        lines+=["",f"The training-only scale audit found the tested L2 gradient magnitudes were "
                  f"{pct(min(row['l2_to_clipped_gradient'] for row in scale))}–"
                  f"{pct(max(row['l2_to_clipped_gradient'] for row in scale))} of a typical clipped PPO gradient norm. "
                  "The scale comparison is descriptive; Adam's adaptive update is not a direct subtraction of these norms."]
    recurrent=defaultdict(list)
    for row in analysis:
        if "memory" in row:
            recurrent[row["name"],row["budget"]].append(row)
    lines+=["","| Recurrent model | Decisions | Cells | Persistent Sharpe | Reset daily | Reset every 5 | Reset every 20 | Same-state Hold flip |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (name,budget),items in recurrent.items():
        levels=[mean(cell["memory"][j]["scores"]["sharpe"] or 0. for cell in items) for j in range(3)]
        lines.append(f"| {name} | {budget} | {len(items)} | {mean(row['original']['sharpe'] or 0. for row in items):.3f} | "
                     +" | ".join(f"{value:.3f}" for value in levels)+
                     f" | {pct(mean(row['same_state_daily_reset']['exact_hold_flip'] for row in items))} |")
    lines+=["","Hidden-state resets are interventions on trained policies and can produce unfamiliar states. They do not recompute features or change execution. The complete diagnostic export includes action differences, actual fills, turnover and cash allocations.",
            "", "## In-sample gaps and allocation timing", "",
            "| Name | Budget | Cells | In-sample Sharpe | Dev Sharpe | Sharpe gap | In-sample CAGR | Dev CAGR | Exposure-matched Sharpe | Dev less static net |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    by=defaultdict(list)
    for item in analysis:
        by[item["name"],item["budget"]].append(item)
    for (name,budget),items in by.items():
        a=mean(row["in_sample"]["sharpe"] or 0. for row in items)
        b=mean(row["original"]["sharpe"] or 0. for row in items)
        sam=mean(row["in_sample"]["cagr"] for row in items)
        outside=mean(row["original"]["cagr"] for row in items)
        timing=[row for row in items if "timing" in row]
        static=f"{mean(row['timing']['static exposure']['metrics']['sharpe'] or 0. for row in timing):.3f}" if timing else "—"
        excess=pct(mean(row["original"]["net_return"]-row["timing"]["static exposure"]["metrics"]["net_return"]
                        for row in timing)) if timing else "—"
        lines.append(f"| {name} | {budget} | {len(items)} | {a:.3f} | {b:.3f} | {a-b:+.3f} | "
                     f"{pct(sam)} | {pct(outside)} | {static} | {excess} |")
    lines+=["","| Policy | Budget | Comparator | Sharpe | Net return | Turnover | Cash |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for (name,budget),items in by.items():
        timing=[row for row in items if "timing" in row]
        if not timing:
            continue
        for label in ("model",*timing[0]["timing"]):
            metrics=[row["original"] if label=="model" else row["timing"][label]["metrics"] for row in timing]
            avg=lambda key:mean(row[key] or 0. for row in metrics)
            cash=mean(row["allocation"]["USD"] for row in metrics)
            lines.append(f"| {name} | {budget} | {label} | {avg('sharpe'):.3f} | "
                         f"{pct(avg('net_return'))} | {avg('turnover'):.2f}× | {pct(cash)} |")
    lines+=["","The static, monthly and risk-matched comparators fit information from each development path. The timing export also contains 1- and 5-session delays and three predeclared target/intensity shuffles. These interventions replay an archived action schedule through the unchanged cost model. They can change realized exposure and turnover, and cannot prove out-of-sample timing skill.",
            "", "### Causal registered benchmarks",""]
    table(lines,[(name,"—",[{"fold":fold,"scores":cohort[name]} for fold,cohort in baseline.items()])
                 for name in next(iter(baseline.values()))])
    trained={}
    for row in sorted(rows,key=lambda row:row["budget"]):
        if row.get("source")!="v4":
            trained[row["name"],row["seed"],row["fold"]]=row
    runtime=state["runtime"]+matched["runtime"]
    diag=read(output/"diagnostic-runtime.json")
    lines += ["", "## Resources and verification", "",
              f"Trained **{len(trained)} new trajectories** and reused archived V4 Control cells. New training consumed "
              f"**{sum(row['budget'] for row in trained.values()):,} decisions** and "
              f"**{sum(row['training']['gradient_updates'] for row in trained.values()):,} actual optimizer minibatches**. "
              f"Measured worker CPU totaled {sum(row['cpu_seconds'] for row in runtime)/60:.2f} minutes for training/evaluation and "
              f"{diag['cpu_seconds']/60:.2f} minutes for diagnostics. Main study wall time was {decision['wall_seconds']/60:.2f} minutes; "
              f"diagnostics took {diag['wall_seconds']/60:.2f} additional wall minutes. Supplemental parameter pairs overlapped the main study.",
              "",
              f"Verified {n:,} export rows and {p:,} paired results. {len(state['failures'])} numerical failures were recorded. "
              f"Protected file counts include {len(after['v1']['research'])} V1 records, {len(after['v1_training_checkpoints'])} V1 training checkpoints, "
              f"{len(after['v2'])} V2, {len(after['v3'])} V3, {len(after['v4'])} V4 and {len(after['v5'])} V5 files. "
              "The 229-session ETF reserve and official paper ledger hashes match. Bitcoin test data remained unopened.",
              "",
              "[Per-fold, per-seed and cost metrics](per-fold-seed-cost.csv) · [Paired Control differences](paired-deltas.csv) · [Timing, memory and training diagnostics](diagnostic-comparisons.csv) · [Frozen architecture audit](architecture-audit.json) · [Registered designs](design.json) · [Promotion gates](selection.json)",
              ""]
    (output/"research-results.md").write_text("\n".join(lines))
    print("Verified",n,"export cells,",p,"paired comparisons,",len(trained),"new trajectories",flush=True)


if __name__=="__main__":
    report()

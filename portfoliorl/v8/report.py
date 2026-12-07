"""Export verified V8 results, learning telemetry, and financial replays."""
from collections import defaultdict
from importlib.metadata import version
from statistics import mean,stdev

from portfoliorl.v2.protocol import SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v3.report import csv_write
from portfoliorl.v4.search import EXTRA_SEEDS,agg,selected_rows
from portfoliorl.v6.report import export,pct,table
from portfoliorl.v6.study import OUTPUT as V6
from portfoliorl.v7.study import OUTPUT as V7
from portfoliorl.v8.study import MID,OUTPUT,read
from portfoliorl.v8.training import BUDGETS,LONG,PILOT


def average_metrics(group,field):
    return mean(row[field] or 0. for row in group)


def report(output=OUTPUT):
    state = read(output/"results.json")
    rows = state["rows"]
    design = read(output/"design.json")
    decision = read(output/"selection.json")
    refined = read(output/"refinement-plan.json")
    diagnostics = read(output/"diagnostics.json")
    benchmarks = read(V2/"results.json")["benchmarks"]
    audit = read(V6/"architecture-audit.json")
    if read(output/"before.json")!=read(output/"after.json"):
        raise ValueError("Protected artifact digests changed")
    n,p = export(output,rows,audit,benchmarks,diagnostics)
    folds = tuple(design["folds"])
    def group(name,budget=MID,seeds=SEEDS,periods=folds):
        return selected_rows(rows,name,budget,periods,seeds)
    lines = ["# PortfolioRL V8 algorithm study","",
             "All arms use the frozen 50-input V1 observation schema, allocation action, turnover reward, 252-session contiguous episode sampling, next-open fills and long-only accounting. The primary experiment uses the same 2010-onward training bars, training-only z-scores and fixed development dates. The 2015–2018 folds nominate and choose checkpoints. The 2019–2021 fold contributes to the gates and had already informed V2–V7. The 2022–2025 test was consumed by V1. No independent permitted evaluation slice was available.",
             "", "## Algorithms and action verification","",
             f"Off-policy training uses Stable-Baselines3 {version('stable-baselines3')} and sb3-contrib {version('sb3-contrib')} on CPU.",
             "",
             "PPO uses the existing clipped policy objective and GAE value targets. Its separate 64×64 tanh actor and critic total 15,309 parameters, including six Gaussian log standard deviations.",
             "",
             "SAC maximizes expected discounted turnover-penalized reward plus entropy. Twin scalar critics regress toward reward plus discounted min-target-Q minus the next-action log probability scaled by alpha. The actor samples a squashed Gaussian and uses its deterministic squashed mean on financial replay. Adaptive alpha starts at 0.1 with target entropy −6. Fixed variants use the listed temperature. Entropy enters optimization only.",
             "",
             "TD3 fits twin scalar critics with the smaller target Q from a noise-smoothed target actor. It updates the deterministic actor and target networks every second critic step. Training exploration adds independent zero-mean Gaussian noise to the six bounded policy outputs and clips to the action bounds. Deterministic replay excludes it.",
             "",
             "TQC extends SAC with two 15-quantile critics and quantile Huber loss. It sorts the 30 target quantiles and drops four upper values in total, then applies the entropy-adjusted bootstrap target. The actor uses mean learned Q. This objective does not directly optimize drawdown or realized portfolio downside.",
             "",
             "All off-policy actors use two 64-unit tanh layers. Each Q network receives 50 state inputs plus six bounded action components and uses two 64-unit tanh layers. Polyak targets, separate Adam optimizers and the replay buffer increase capacity and computation versus PPO. Replay retains explicit next observations and timeout masks, so time-limit transitions bootstrap.",
             "",
             "Action round-trip tests exercise exact Hold, consecutive partial rebalances, concentrated and diversified targets, and exact full liquidation at the environment boundary. Portfolio accounting confirmed nonnegative cash and holdings. The signed final action coordinate uses the original zero gate. Tanhing finite actor outputs approaches +1 analytically and can reach it through finite-precision saturation (TD3 exploration can also clip at +1). Exact liquidation is available at the interface, and deterministic interior outputs can only approach full liquidation in one step. No action transform or minimum Hold rule was added.",
             "",
             "[Stable-Baselines3 SAC](https://stable-baselines3.readthedocs.io/en/master/modules/sac.html) · [Stable-Baselines3 TD3](https://stable-baselines3.readthedocs.io/en/master/modules/td3.html) · [sb3-contrib TQC](https://sb3-contrib.readthedocs.io/en/master/modules/tqc.html)",
             "", "| Family | Actor | Critics | Trainable total | Actor target | Critic target |",
             "| --- | ---: | ---: | ---: | ---: | ---: |",
             "| PPO | 7,820 incl. log std | 7,489 | 15,309 | — | — |"]
    for family in ("SAC","TD3","TQC"):
        candidate = next((r for r in rows if r["algorithm"]==family),None)
        if candidate:
            m = candidate["parameters"]
            lines.append(f"| {family} | {m['actor']:,} | {m['critic']:,} | {m['total']:,} | {m['actor_target']:,} | {m['critic_target']:,} |")
    lines += ["","## Pilot feasibility","",
              "| Configuration | Worker wall sec | Replay MiB | Critic steps | Bellman RMSE | Exact Hold (1× replay) |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for entry in state["runtime"]:
        if entry["stage"]!="A pilot":
            continue
        r, = group(entry["name"],PILOT,(42,),folds[:1])
        t = r["training"]
        lines.append(f"| {r['name']} | {entry['wall_seconds']:.2f} | {t['replay']['allocated_buffer_bytes']/2**20:.2f} | "
                     f"{t['critic_updates']:,} | {t['critic']['bellman_rmse']:.4f} | {pct(r['scores']['1']['zero_intensity_fraction'])} |")
    lines += ["","## Registered grid and refinement","",
              "The replay search uses 10,000, 50,000 and conditional 100,000 transition capacities. A 250,000-slot buffer would allocate substantially more memory while retaining only 352 extra transitions at 100,352 decisions. The study uses one critic update every four or two decisions, after the learning-start threshold.",
              "",
              "| Name | Family | LR | Gamma | Batch | Buffer | Warm-up | Nominal critic updates / decision | Tau | Temperature / TD3 noise |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    cfgs = {**design["grid"],**{k:v["configuration"] for k,v in refined.items()}}
    for name,cfg in cfgs.items():
        lines.append(f"| {name} | {cfg['family']} | {cfg['rate']:g} | {cfg['gamma']} | {cfg['batch']} | {cfg['buffer']:,} | "
                     f"{cfg['warmup']:,} | {cfg['gradients']/cfg['frequency']:.2f} | {cfg['tau']:g} | "
                     f"{cfg['noise'] if cfg['family']=='TD3' else cfg['entropy']} |")
    table(lines,[("Control",MID,group("Control",MID,(42,)))]+[
         (name,budget,group(name,budget,(42,))) for name in cfgs for budget in BUDGETS if group(name,budget,(42,))])
    lines += ["","## Confirmation, checkpoint choice, and promotion",""]
    table(lines,[(name,b,group(name,b)) for name in ("Control",*decision["confirmed"])
                 for b in (*BUDGETS,LONG) if len(group(name,b))==9])
    lines += ["",f"Best confirmed configuration by the registered early-fold ranking at 100,352 decisions is **{decision['leader'] or 'none'}**.",
              f"Research incumbent decision is **{', '.join(decision['promoted']) or 'retain V1 PPO at 250,880 decisions'}**.",
              f"Bootstrap interaction parents meeting the registered trigger: {', '.join(decision['bootstrap']) or 'none'}.",
              "", "| Configuration | Budget | Mean Sharpe by seed | Seed SD | Fold SD | Fold Sharpe Δ vs PPO |",
              "| --- | ---: | --- | ---: | ---: | --- |"]
    for name in ("Control",*decision["confirmed"]):
        b = decision["chosen"].get(name,MID)
        if len(group(name,b))!=9:
            continue
        s = [agg(group(name,b,(seed,))) for seed in SEEDS]
        f = [agg(group(name,b,periods=(fold,))) for fold in folds]
        delta = [value-agg(group("Control",b,periods=(fold,))) for fold,value in zip(folds,f)]
        lines.append(f"| {name} | {b:,} | "+" / ".join(f"{v:.3f}" for v in s)+
                     f" | {stdev(s):.3f} | {stdev(f):.3f} | "+" / ".join(f"{v:+.3f}" for v in delta)+" |")
    lines += ["","| Configuration | Budget | Existing gates |","| --- | ---: | --- |"]
    for name,values in decision["checks"].items():
        for b,checks in values.items():
            lines.append(f"| {name} | {b} | "+", ".join(f"{k} {'pass' if ok else 'fail'}" for k,ok in checks.items())+" |")
        extra = group(name,decision["chosen"][name],EXTRA_SEEDS)
        if extra:
            base = group("Control",decision["chosen"][name],EXTRA_SEEDS)
            if len(extra)==len(base)==6:
                lines.append(f"| {name} additional seeds | {decision['chosen'][name]} | Exploratory paired Sharpe Δ {agg(extra)-agg(base):+.3f} |")
                original = group(name,decision["chosen"][name])
                original_peer = group("Control",decision["chosen"][name])
                lines.append(f"| {name} pooled five seeds | {decision['chosen'][name]} | "
                             f"Descriptive Sharpe {agg(original+extra):.3f} vs PPO {agg(original_peer+base):.3f} |")
    if decision["bootstrap"]:
        v7 = read(V7/"results.json")["rows"]
        ppo_augmented = selected_rows(v7,"Bootstrap60-50",MID,folds,SEEDS)
        entries = [("V1 PPO original",MID,group("Control")),("V7 PPO Bootstrap60-50",MID,ppo_augmented)]
        for parent in decision["bootstrap"]:
            entries += [(parent,MID,group(parent)),(f"{parent}-bootstrap",MID,group(f"{parent}-bootstrap"))]
        lines += ["","### Training-diversity interaction",""]
        table(lines,[entry for entry in entries if entry[-1]])
    diagnostics_by = defaultdict(list)
    for row in diagnostics:
        diagnostics_by[row["name"],row["budget"]].append(row)
    lines += ["","## Training and development generalization","",
              "| Policy | Budget | Cells | In-sample Sharpe | Dev Sharpe | Sharpe gap | In-sample net | Dev net |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (name,b),g in diagnostics_by.items():
        t,d = ([r[key] for r in g] for key in ("in_sample","original"))
        a,z = average_metrics(t,"sharpe"),average_metrics(d,"sharpe")
        lines.append(f"| {name} | {b:,} | {len(g)} | {a:.3f} | {z:.3f} | {a-z:+.3f} | "
                     f"{pct(average_metrics(t,'net_return'))} | {pct(average_metrics(d,'net_return'))} |")
    training = []
    execution = []
    development_critic = []
    for row in rows:
        k = {key:row[key] for key in ("name","budget","fold","seed","algorithm")}
        t = row["training"]
        critic = t.get("critic",{})
        replay = t.get("replay",{})
        training.append({**k,**{k:v for k,v in t.items() if k not in ("replay","last_rollout","critic","session_visits")},
                         **{f"replay_{k}":v for k,v in replay.items()},**critic,
                         **{f"last_optimizer_{k}":v for k,v in t["last_rollout"].items() if isinstance(v,(float,int))}})
    for row in diagnostics:
        k = {key:row[key] for key in ("name","budget","fold","seed","algorithm")}
        execution.append({**k,**row["patience"]})
        if row["development_critic"]:
            development_critic.append({**k,**row["development_critic"]})
    csv_write(output/"training-replay-critic.csv",training)
    csv_write(output/"learned-patience.csv",execution)
    if development_critic:
        csv_write(output/"development-critic.csv",development_critic)
    csv_write(output/"worker-runtime.csv",state["runtime"])
    lines += ["","Replay age is measured in elapsed environment decisions. The replay report counts rounded portfolio feature vectors separately from unique market dates, and records actual simulated and real exposure, sample draws, age, and the number of optimizer steps. Near-duplicate historical dates remain common across episodes.",
              "",
              "| Seed-42 arm at 100,352 | Avg replay entries | Avg real dates in buffer | Avg unique portfolio vectors | Mean sampled age | Critic updates | Actor updates | Mean Bellman RMSE |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in cfgs:
        g = group(name,MID,(42,))
        if g:
            t = [r["training"] for r in g]
            replay = [r["replay"] for r in t]
            stats = [average_metrics(replay,key) for key in ("transitions","real_dates","unique_rounded_portfolio_states","mean_age_at_sample")]
            stats += [average_metrics(t,key) for key in ("critic_updates","actor_updates")]
            lines.append(f"| {name} | "+" | ".join(f"{v:,.0f}" for v in stats)+
                         f" | {average_metrics([r['critic'] for r in t],'bellman_rmse'):.4f} |")
    lines += ["","### Approximate optimizer-budget comparisons","",
              "The comparison picks the saved checkpoint nearest in optimizer calls to the seed-42 PPO 100,352-decision checkpoint. Off-policy actor, critic and temperature steps perform different work from a joint PPO minibatch, so this is an update-count comparison. Worker CPU is reported separately for each executed stage.",
              "", "| Arm | Environment decisions | Mean total optimizer calls | Seed-42 Sharpe |",
              "| --- | ---: | ---: | ---: |"]
    base = group("Control",MID,(42,))
    count = lambda cells:mean(r["training"]["gradient_updates"] for r in cells)
    target = count(base)
    lines.append(f"| Control | {MID:,} | {target:,.0f} | {agg(base):.3f} |")
    for name in cfgs:
        candidates = [(b,group(name,b,(42,))) for b in BUDGETS]
        available = [(b,g) for b,g in candidates if len(g)==len(folds)]
        if available:
            b,g = min(available,key=lambda pair:abs(count(pair[1])-target))
            lines.append(f"| {name} | {b:,} | {count(g):,.0f} | {agg(g):.3f} |")
    lines += ["","Development Q predictions are aligned to the same archived state and action and compared with the following 126 reward observations discounted with the model’s gamma. These targets omit the terminal continuation value and stochastic entropy term. Differences are descriptive and do not establish Q overestimation. The replay Bellman probe separately uses target networks, timeout masks, stochastic entropy or target smoothing, and TQC truncation.",
              "", "| Policy | Decisions | Cells | Mean predicted Q | Mean realized reward target | Mean signed gap | Mean RMSE |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (name,b),g in diagnostics_by.items():
        data = [r["development_critic"] for r in g if r["development_critic"] is not None]
        if data:
            values = [average_metrics(data,key) for key in ("q_mean","realized_discounted_reward_mean",
                                                            "q_minus_realized_mean","q_minus_realized_rmse")]
            lines.append(f"| {name} | {b:,} | {len(data)} | "+" | ".join(f"{v:.3f}" for v in values)+" |")
    lines += [
              "", "## Allocation timing and learned patience","",
              "| Policy | Decisions | Cells | Replay strategy | Sharpe | Net return | Turnover | Mean cash |",
              "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for (name,b),g in diagnostics_by.items():
        selected = [r for r in g if "timing" in r]
        if not selected:
            continue
        for label in ("policy",*selected[0]["timing"]):
            data = [r["original"] if label=="policy" else r["timing"][label]["metrics"] for r in selected]
            lines.append(f"| {name} | {b:,} | {len(data)} | {label} | {average_metrics(data,'sharpe'):.3f} | "
                         f"{pct(average_metrics(data,'net_return'))} | {average_metrics(data,'turnover'):.2f}× | "
                         f"{pct(mean(r['allocation']['USD'] for r in data))} |")
    lines += ["","Static, monthly exposure and risk matches use retrospective development exposure. Delay and shuffle tests can alter costs and realized exposure. They are diagnostics rather than causal trading benchmarks.",
              "", "| Policy | Budget | Cells | Exact Hold | Actual no-fill | Positive requests without fill | Longest Hold mean | Consecutive fills | Near-saturated components |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (name,b),g in diagnostics_by.items():
        data = [r["patience"] for r in g]
        avg = lambda key:average_metrics(data,key)
        lines.append(f"| {name} | {b:,} | {len(g)} | {pct(avg('hold_fraction'))} | {pct(avg('no_fill_fraction'))} | "
                     f"{pct(avg('positive_request_without_fill_fraction'))} | {avg('longest_hold_streak'):.1f} | "
                     f"{pct(avg('consecutive_fill_fraction'))} | {pct(avg('near_abs_all_component_saturation'))} |")
    lines += ["","### Causal benchmarks",""]
    table(lines,[(name,"—",[{"fold":fold,"scores":cohort[name]} for fold,cohort in benchmarks.items()])
                 for name in next(iter(benchmarks.values()))])
    top = {}
    for row in sorted(rows,key=lambda r:r["budget"]):
        if row.get("source")!="v4":
            top[row["name"],row["seed"],row["fold"]] = row["training"]
    diag = read(output/"diagnostic-runtime.json")
    verification = read(output/"tests.json")["summary"] if (output/"tests.json").exists() else "see test runner"
    lines += ["","## Runtime and verification","",
              f"Ran {len(top)} new trajectories over {sum(t['decisions'] for t in top.values()):,} environment decisions. "
              f"Off-policy optimizer steps totaled {sum(t['gradient_updates'] for t in top.values()):,}, comprising "
              f"{sum(t['critic_updates'] for t in top.values()):,} critic, {sum(t['actor_updates'] for t in top.values()):,} actor, "
              f"and {sum(t['temperature_updates'] for t in top.values()):,} temperature updates. "
              f"Recorded worker CPU was {sum(r['cpu_seconds'] for r in state['runtime'])/60:.2f} minutes. "
              f"The registered study took {decision['wall_seconds']/60:.2f} wall minutes. "
              f"Diagnostics took {diag['wall_seconds']/60:.2f} wall and {diag['cpu_seconds']/60:.2f} worker CPU minutes.",
              "",
              f"Verified {n:,} financial and benchmark rows and {p:,} paired comparisons against archived replays. "
              f"Runner recorded {len(state['failures'])} rejected cells. Automated verification: {verification}. "
              "Exact CPU continuation checked online and target parameters, replay contents and sampled indices, RNG and environment state, timestep counters and temperatures. Retained full replay state at the latest checkpoint of each trajectory and model-only earlier evaluation snapshots. "
              "V1–V7 and all official paper ledger hashes matched. The two reserve digests matched and both reserves stayed sealed.",
              "",
              "[Financial outcomes](per-fold-seed-cost.csv) · [Paired differences](paired-deltas.csv) · "
              "[Training, replay, and critic](training-replay-critic.csv) · [Timing and generalization](diagnostic-comparisons.csv) · "
              "[Learned patience](learned-patience.csv) · [Action audit](action-audit.json) · "
              "[Development critic alignment](development-critic.csv) · [Worker runtime](worker-runtime.csv) · "
              "[Registered design](design.json) · [Promotions](selection.json)",
              ""]
    (output/"research-results.md").write_text("\n".join(lines))
    print("Verified",n,"financial rows and",p,"paired comparisons",flush=True)


if __name__=="__main__":
    report()

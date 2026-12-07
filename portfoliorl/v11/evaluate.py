"""One authorized panel replay; stop on digest, sample, or accounting differences."""
import argparse
import fcntl
import gzip
import json
from itertools import groupby
from pathlib import Path
from time import perf_counter

import exchange_calendars as xc
import numpy as np
import pandas as pd

from cryptorl.etf.data import DEFAULT,UNIVERSE,digest,load,parse,write
from cryptorl.etf.env import INITIAL,PortfolioEnv
from cryptorl.etf.evaluate import benchmark,metrics
from portfoliorl.v2.features import ObservationEnv,market,WARMUP
from portfoliorl.v4.training import MeasuredPPO
from portfoliorl.v8.training import ALGORITHMS
from portfoliorl.v11.protocol import AUTHORIZATION,OUTPUT,RESERVE,authorization,freeze,locked,now,protect,verify_reserve


def price_parts(body):
    result, = body["chart"]["result"]
    dates = pd.to_datetime(result["timestamp"],unit="s",utc=True).tz_convert("America/New_York")
    dates = dates.tz_localize(None).normalize()
    quoted = np.asarray(result["indicators"]["quote"][0]["close"],dtype=float)
    adjusted = np.asarray(result["indicators"]["adjclose"][0]["adjclose"],dtype=float)
    return dates,quoted,adjusted/quoted,result.get("events",{})


def actions_audit(body,symbol,expected,previous_factor,previous_close):
    dates,quoted,factor,events = price_parts(body)
    if not dates.equals(expected) or not np.isfinite(factor).all() or (factor<=0).any():
        raise ValueError(f"{symbol} adjustment clock differs")
    distributions = {}
    for kind in ("dividends","capitalGains"):
        for row in events.get(kind,{}).values():
            session = pd.Timestamp(row["date"],unit="s",tz="UTC").tz_convert("America/New_York").tz_localize(None).normalize()
            if session not in dates or not np.isfinite(row["amount"]) or row["amount"]<=0:
                raise ValueError(f"{symbol} invalid corporate distribution")
            distributions[session] = distributions.get(session,0.)+row["amount"]
    for row in events.get("splits",{}).values():
        session = pd.Timestamp(row["date"],unit="s",tz="UTC").tz_convert("America/New_York").tz_localize(None).normalize()
        if session not in dates or not (row["numerator"]>0 and row["denominator"]>0):
            raise ValueError(f"{symbol} invalid split metadata")
    prev_quote = np.r_[previous_close,quoted[:-1]]
    amounts = np.array([distributions.get(day,0.) for day in dates])
    expected_factor_ratio = 1-amounts/prev_quote
    actual = np.r_[previous_factor,factor[:-1]]/factor
    deviations = np.abs(actual-expected_factor_ratio)
    if deviations.max()>0.0005:
        raise ValueError(f"{symbol} unexplained adjustment factor discrepancy on {dates[int(np.argmax(deviations))].date()} "
                         f"(relative error {deviations.max():.6f})")
    return {"distribution_count":len(distributions),"split_count":len(events.get("splits",{})),
            "max_adjustment_ratio_error":float(deviations.max()),"seam_adjustment_ratio_error":float(deviations[0])}


def load_market(root,protocol):
    manifest,sha = verify_reserve(root)
    if sha!=protocol["reserve_manifest_sha256"] or manifest["files"]!=protocol["reserve_asset_sha256"]:
        raise ValueError("ETF reserve differs from locked digest")
    cal = xc.get_calendar("XNYS",start="2024-01-01",end="2026-11-30")
    calendar = cal.sessions.tz_localize(None)
    expected = calendar[(calendar>=pd.Timestamp(protocol["first"]))&(calendar<=pd.Timestamp(protocol["last"]))]
    if len(expected)!=protocol["sessions_per_symbol"] or str(expected[0].date())!=protocol["first"] or str(expected[-1].date())!=protocol["last"]:
        raise ValueError("Fixed evaluation dates differ from registered XNYS calendar")
    warm = load(DEFAULT,"test",frozen=True).tail(320)
    if not warm.index.equals(calendar[calendar<expected[0]][-320:]) or str(warm.index[-1].date())!="2025-12-31":
        raise ValueError("Pre-reserve warm-up date eligibility differs")
    market_frames = {}
    attributes = {}
    for symbol in UNIVERSE:
        source = root/f"{symbol}.json"
        body = json.loads(source.read_text())
        parsed,event_counts = parse(body,symbol)
        if not parsed.index.equals(expected):
            raise ValueError(f"{symbol} missing, extra, or duplicate exchange sessions")
        old = json.loads((DEFAULT/"source"/f"{symbol}.json").read_text())
        if digest(DEFAULT/"source"/f"{symbol}.json")!=json.loads((DEFAULT/"dataset.json").read_text())["sources"][symbol]["sha256"]:
            raise ValueError("Legacy warm-up source digest differs")
        previous_dates,previous_close,previous_factor,_ = price_parts(old)
        idx = previous_dates.get_loc(warm.index[-1])
        info = actions_audit(body,symbol,expected,previous_factor[idx],previous_close[idx])
        if not np.isclose(warm[symbol].close.iloc[-1],previous_close[idx]*previous_factor[idx],rtol=1e-9):
            raise ValueError("Warm-up adjusted price differs from frozen archive")
        attributes[symbol] = {"sessions":len(parsed),"corporate_actions":event_counts,**info,
                              "payload_sha256":manifest["files"][source.name]}
        market_frames[symbol] = parsed
    combined = pd.concat((warm,pd.concat(market_frames,axis=1)))
    if not combined.index.equals(calendar[-len(combined):]) or not np.isfinite(combined.to_numpy()).all():
        raise ValueError("Market and warm-up join differs")
    features = market(combined,())
    prefix_features = market(warm,())
    # A close observation at the seam must be independent of all reserve rows.
    np.testing.assert_allclose(features.loc[warm.index[-1]],prefix_features.iloc[-1],atol=1e-12,rtol=0)
    if not np.isfinite(features.iloc[WARMUP:].to_numpy()).all():
        raise ValueError("Warm-up failed finite indicator coverage")
    audit = {"verified_at_utc":now(),"assets":attributes,"warmup_start":str(warm.index[0].date()),
             "warmup_last":str(warm.index[-1].date()),"warmup_sessions":len(warm),
             "eligible_dates":[str(d.date()) for d in expected],"seam_prefix_verified":True,
             "note":"2022–2025 historical test bars used only for pre-reserve warming, with no portfolio replay."}
    return combined,features,expected,audit


def env_for(frame,features,item,cost,start):
    if item["cohort"]=="V1-frozen":
        return PortfolioEnv(frame,item["normalizer"],start=start,cost=cost,reward=tuple(item["reward"]))
    return ObservationEnv(frame,features,item["normalizer"],groups=(),start=start,cost=cost,reward=tuple(item["reward"]))


def attribution(old_shares,new_shares,prior_close,opened,close,fees,slippage):
    vector = old_shares*(opened-prior_close)+new_shares*(close-opened)
    return {**dict(zip(UNIVERSE,vector.tolist())),"cash":0.,"fees":-fees,"slippage":-slippage}


def financial_metrics(rows):
    m = metrics(rows,UNIVERSE)
    fills = np.asarray([bool(r["trades"]) for r in rows])
    holds = np.asarray([r["intensity"]==0 for r in rows])
    legs = [trade["quantity"]*trade["price"] for r in rows for trade in r["trades"]]
    fees = sum(r["fees"] for r in rows)
    slippage = sum(r["slippage"] for r in rows)
    gross_gain = m["ending_equity"]-INITIAL+m["costs"]
    m.update(fees=fees,slippage=slippage,concentration=float(np.square([r["weights"] for r in rows]).sum(axis=1).mean()),
             exact_hold_fraction=float(holds.mean()),no_fill_fraction=float((~fills).mean()),
             positive_intensity_no_fill_fraction=float((~fills&~holds).mean()),
             consecutive_rebalance_fraction=float((fills[:-1]&fills[1:]).mean()),
             longest_hold=max((len(list(g)) for key,g in groupby(holds) if key),default=0),
             intensity_quantiles=np.quantile([r["intensity"] for r in rows],[.1,.5,.9]).tolist(),
             mean_trade_size=float(np.mean(legs)) if legs else 0.,cost_fraction_initial=m["costs"]/INITIAL,
             cost_fraction_gross_gains=m["costs"]/gross_gain if gross_gain>0 else None,
             attribution={k:sum(r["attribution"][k] for r in rows) for k in (*UNIVERSE,"cash","fees","slippage")})
    if abs(sum(m["attribution"].values())-(m["ending_equity"]-INITIAL))>1e-6:
        raise ValueError("Full-period portfolio attribution does not reconcile")
    return m


def replay(env,model=None,name=None):
    obs,_ = env.reset()
    decision = benchmark(name,env) if model is None else None
    rows = []
    for n in range(env.last-env.i):
        shares = env.shares.copy()
        equity, prior_close = env.equity,env.closes[env.i]
        if model is not None:
            import torch
            with torch.no_grad():
                tensor,_ = model.policy.obs_to_tensor(obs)
                raw = model.policy._predict(tensor,deterministic=True).numpy()[0]
                action = model.policy.unscale_action(raw) if model.policy.squash_output else raw.clip(-1,1)
                pre_squash = model.policy.actor.get_action_dist_params(tensor)[0].numpy()[0] if model.policy.squash_output else raw
            obs,_,_,_,item = env.step(action)
            item["raw_model_action"],item["raw_pre_squash_mean"] = raw.tolist(),pre_squash.tolist()
        else:
            target,intensity = decision(obs,n)
            obs,_,_,_,item = env.rebalance(target,intensity)
            item["raw_model_action"],item["raw_pre_squash_mean"] = None,None
        item["previous_close"] = prior_close.tolist()
        item["requested_hold"] = item["intensity"]==0
        item["previous_equity"] = equity
        item["attribution"] = attribution(shares,env.shares,prior_close,np.asarray(item["open"]),np.asarray(item["close"]),
                                          item["fees"],item["slippage"])
        if abs(sum(item["attribution"].values())-(item["equity"]-equity))>1e-7:
            raise ValueError("Daily asset attribution does not reconcile")
        rows.append(item)
    return {"metrics":financial_metrics(rows),"replay":rows}


def consume(output,sha,protocol):
    path = output/"consumption.json"
    value = {"state":"consumed-for-independent-evaluation","replay_started_at_utc":now(),
             "protocol_sha256":sha,"reserve_manifest_sha256":protocol["reserve_manifest_sha256"],
             "reserve_asset_sha256":protocol["reserve_asset_sha256"],"completed":False,
             "bitcoin":"sealed and ineligible"}
    with path.open("x") as stream:
        json.dump(value,stream,indent=2)
        stream.write("\n")
    return value


def run(output,brief,ack):
    clock = perf_counter()
    if (output/"consumption.json").exists():
        raise PermissionError("The one-time evaluation has already been started")
    if not (output/"frozen-protocol.json").exists():
        freeze(output,brief,ack)
    protocol,sha = locked(output)
    if authorization(brief,ack)!=protocol["authorization_attachment_sha256"]:
        raise PermissionError("Locked evaluation authorization changed")
    market,features,dates,audit = load_market(RESERVE,protocol)
    write(output/"price-integrity-audit.json",audit)
    if protect()!=json.loads((output/"before.json").read_text()):
        raise ValueError("A protected artifact changed before financial evaluation")
    models = []
    for item in protocol["panel"]:
        if digest(Path(item["path"]))!=item["sha256"] or digest(Path(item["normalizer_path"]))!=item["normalizer_container_sha256"]:
            raise ValueError("Registered model or normalizer digest differs")
        klass = MeasuredPPO if item["algorithm"]=="PPO" else ALGORITHMS[item["algorithm"]]
        models.append((item,klass.load(item["path"],device="cpu")))
    consumed = consume(output,sha,protocol)
    replay_root = output/"replays"
    replay_root.mkdir()
    today = dates.strftime("%Y-%m-%d").tolist()
    summaries = []
    for cost in protocol["cost_multipliers"]:
        for item,model in models+[(dict(cohort=name,seed=None),None) for name in protocol["benchmarks"]]:
            env = env_for(market,features,item if model else protocol["panel"][0],cost,dates[0])
            name = None if model else item["cohort"]
            result = replay(env,model=model,name=name)
            days = [r["date"] for r in result["replay"]]
            if days!=today:
                raise ValueError("Replay failed to use all fixed dates")
            name = item["cohort"].replace(" ","_")
            suffix = f"-seed{item['seed']}" if model else ""
            file = replay_root/f"{name}{suffix}-cost{cost}.json.gz"
            with gzip.open(file,"wt",compresslevel=4) as stream:
                json.dump(result,stream,allow_nan=False,separators=(",",":"))
            summaries.append({"cohort":item["cohort"],"seed":item["seed"],"cost":cost,
                              "replay":str(file.relative_to(output)),"sha256":digest(file),"metrics":result["metrics"]})
    if len(summaries)!=48:
        raise ValueError("Registered replay cardinality differs")
    after = protect()
    if after!=json.loads((output/"before.json").read_text()):
        raise ValueError("A protected artifact changed")
    write(output/"after.json",after)
    write(output/"financial-results.json",{"protocol_sha256":sha,"wall_seconds":perf_counter()-clock,"results":summaries})
    consumed.update(completed=True,completed_at_utc=now(),financial_results_sha256=digest(output/"financial-results.json"))
    write(output/"consumption.json",consumed)
    print("Completed and preserved 48 registered replays",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization",type=Path,default=AUTHORIZATION)
    parser.add_argument("--acknowledgment",required=True)
    a = parser.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/".lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(OUTPUT,a.authorization,a.acknowledgment)

"""Read-only development feature audits and paired observation interventions."""

import argparse
import gzip
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from cryptorl.etf.data import DEFAULT, load, write
from cryptorl.etf.env import PortfolioEnv, market_features, project
from portfoliorl.v2.features import GROUPS, WARMUP, market
from portfoliorl.v2.protocol import folds
from portfoliorl.v2.run import OUTPUT, build, make_env


def correlations(frame, threshold=.85):
    matrix = frame.corr()
    return sorted([{"left":".".join(left),"right":".".join(right),"correlation":float(matrix.at[left,right])}
                   for left,right in combinations(frame.columns,2) if abs(matrix.at[left,right])>=threshold],
                  key=lambda row:abs(row["correlation"]),reverse=True)


def audit_v1_portfolio():
    """Reconstruct portfolio observations on a previously recorded development replay."""
    sealed = json.loads((DEFAULT/"freeze.json").read_text())
    history = pd.concat([load(DEFAULT,"train").tail(200),load(DEFAULT,"development")])
    env = PortfolioEnv(history,sealed["normalizer"],start=history.index[200])
    obs,_ = env.reset()
    name = sealed["selection"]["models"][0]
    with gzip.open(DEFAULT/"development"/f"{name}-1.json.gz","rt") as stream:
        decisions = json.load(stream)["replay"]
    observations = []
    for row in decisions:
        observations.append(obs[-10:].tolist())
        obs,_,_,_,outcome = env.step(row["action"])
        if outcome["date"]!=row["date"] or not np.isclose(outcome["equity"],row["equity"],rtol=0,atol=1e-8):
            raise ValueError("V1 observation audit did not match recorded development replay")
    names = (*sealed["universe"],"USD","log_equity","drawdown","recent_turnover",
             "recent_cost_fraction","bounded_age")
    return {"checkpoint":name,"sessions":len(decisions),
            "observations":{key:{"p01_p50_p99":col.quantile([.01,.5,.99]).tolist(),
                                "fraction_zero":float(col.eq(0).mean()),"fraction_one":float(col.eq(1).mean())}
                            for key,col in pd.DataFrame(observations,columns=names).items()}}


def audit(output):
    raw = market_features(load(DEFAULT,"train"))
    rows = raw.dropna()
    norms = (rows-rows.mean())/rows.std(ddof=0).clip(lower=1e-8)
    result = {"v1_dimensions":50,"market_dimensions":40,"portfolio_dimensions":10,
              "earliest_ready":str(rows.index[0].date()),"eligible_training_sessions":len(rows),
              "training_raw_quantiles":{f"{symbol}.{name}":{
                  "p01_p50_p99":series.quantile([.01,.5,.99]).tolist(),
                  "mean":float(series.mean()),"std":float(series.std(ddof=0)),
                  "abs_z_above_3":float(norms[symbol,name].abs().gt(3).mean()),
                  "abs_z_above_5":float(norms[symbol,name].abs().gt(5).mean()),
              } for (symbol,name),series in rows.items()},
              "v1_correlated_pairs":correlations(rows),"v1_portfolio":audit_v1_portfolio(),"fold_checks":{}}
    for fold in folds():
        features = market(fold.history,GROUPS["All"])
        train = features.loc[fold.train.index].iloc[WARMUP:]
        validation = features.loc[fold.evaluation]
        z = (validation-train.mean())/train.std(ddof=0).clip(lower=1e-8)
        result["fold_checks"][fold.name] = {
            "training_correlated_pairs":correlations(train),
            "mean_by_group_fraction_abs_z_above_3":{
                key:float((chunk.abs()>3).to_numpy().mean()) for key,chunk in z.T.groupby(level=0)
            },
            "mean_by_group_fraction_abs_z_above_5":{
                key:float((chunk.abs()>5).to_numpy().mean()) for key,chunk in z.T.groupby(level=0)
            },
        }
    write(output/"feature-audit.json",result)
    return result


def average_effect(samples, symbols):
    if not len(samples):
        return None
    count = len(samples)
    # Compare potential target and deployed partial-target signals independently.
    target = np.array([row[0] for row in samples])
    effective = np.array([row[1] for row in samples])
    intensity = np.array([row[2] for row in samples])
    return {"sessions":count,"target_l1_mean":float(np.abs(target).sum(axis=1).mean()),
            "effective_weight_l1_mean":float(np.abs(effective).sum(axis=1).mean()),
            "intensity_absolute_mean":float(np.abs(intensity).mean()),
            "intensity_signed_mean":float(intensity.mean()),
            "intensity_gate_flips":sum(row[3] for row in samples),
            "signed_effective_weights":dict(zip([*symbols,"USD"],effective.mean(axis=0).tolist()))}


def paired(output):
    torch.set_num_threads(1)
    results = json.loads((output/"results.json").read_text())
    rows = {row["label"]:row for row in results["runs"]}
    findings = []
    for fold in folds():
        valuation = fold.history.xs("close",axis=1,level=1)[["SPY","QQQ"]]
        equivalent = valuation.pct_change().mean(axis=1)
        regime_return = (1+equivalent).rolling(20).apply(np.prod,raw=True)-1
        regime_vol = equivalent.rolling(20).std()*np.sqrt(252)
        for config, groups in GROUPS.items():
            label = f"{fold.name}-{config}-seed42-50000"
            if not groups or label not in rows:
                continue
            prepared_features = build(fold,config)
            env = make_env(fold,config,prepared_features)
            model = PPO.load(output/f"{label}.zip",device="cpu")
            obs,_ = env.reset()
            samples = {group:[] for group in groups}
            extra_columns = env.extra_groups.shape[0]
            first_extra = env.observation_space.shape[0]-extra_columns-(len(env.symbols)+4 if "P" in groups else 0)
            subset_fields = {
                "M-long": ("M", ("return120","return252","distance_sma200")),
                "G-volatility": ("G",("vol10_to_60","downside_share20")),
            }
            specified = {}
            # Market additions are contiguous after the original 50 V1 fields.
            if extra_columns:
                full_features,_,_ = prepared_features
                names = full_features.columns[-extra_columns:]
                for subset,(group,suffixes) in subset_fields.items():
                    if group in groups:
                        specified[subset] = [first_extra+j for j,(kind,col) in enumerate(names)
                                            if kind==group and col.rsplit(".",1)[-1] in suffixes]
                        samples[subset] = []
            for _ in fold.evaluation:
                value,_ = model.predict(obs,deterministic=True)
                action = np.asarray(value,dtype=np.float64)
                weights = np.r_[env.shares*env.closes[env.i],env.cash]/env.equity
                target = project(action[:-1])
                intensity = max(0.,action[-1])
                deployed = intensity*(target-weights)
                date = env.dates[env.i]
                for group in samples:
                    env.neutralize = None if group in specified else group
                    input_vector = env.observation()
                    if group in specified:
                        input_vector[specified[group]] = 0.
                    alternative,_ = model.predict(input_vector,deterministic=True)
                    alternative = alternative.astype(np.float64)
                    neutral_target = project(alternative[:-1])
                    neutral_intensity = max(0.,alternative[-1])
                    changes = (target-neutral_target,deployed-neutral_intensity*(neutral_target-weights),
                               intensity-neutral_intensity,int((intensity==0)!=(neutral_intensity==0)),
                               float(regime_return.loc[date]),float(regime_vol.loc[date]))
                    samples[group].append(changes)
                env.neutralize = None
                obs,_,_,_,_ = env.step(action)
            for group, changes in samples.items():
                findings.append({"label":label,"config":config,"group":group,"fold":fold.name,
                                 "all":average_effect(changes,env.symbols),
                                 "equities_falling":average_effect([row for row in changes if row[4]<-.02],env.symbols),
                                 "high_volatility":average_effect([row for row in changes if row[5]>=.20],env.symbols),
                                 "low_volatility":average_effect([row for row in changes if row[5]<.12],env.symbols)})
    write(output/"paired-action-sensitivity.json",findings)


def behavior(output):
    """Classify real policy decisions with trailing market conditions at the decision close."""
    results = read_json(output/"results.json")
    selection = read_json(output/"confirmation-design.json")
    fold_map = {fold.name:fold for fold in folds()}
    findings = []
    for row in results["runs"]:
        if row["budget"]!=50000 or row["config"] not in selection["cohorts"]:
            continue
        fold = fold_map[row["fold"]]
        with gzip.open(output/f'{row["label"]}-cost1.json.gz',"rt") as stream:
            replay = json.load(stream)["replay"]
        equity = fold.history.xs("close",axis=1,level=1)[["SPY","QQQ"]].pct_change().mean(axis=1)
        trend = (1+equity).rolling(20).apply(np.prod,raw=True)-1
        volatility = equity.rolling(20).std()*np.sqrt(252)
        dates = pd.DatetimeIndex([record["decision"] for record in replay])
        drift = trend.reindex(dates)
        vol = volatility.reindex(dates)
        weights = np.array([record["weights"] for record in replay])
        fills = np.array([bool(record["trades"]) for record in replay])
        intensity = np.array([record["intensity"] for record in replay])
        for name,mask in {"rising":drift.gt(.02),"falling":drift.lt(-.02),
                          "high_volatility":vol.ge(.20),"low_volatility":vol.lt(.12)}.items():
            mask = mask.to_numpy()
            if not mask.any():
                continue
            findings.append({"label":row["label"],"config":row["config"],"fold":row["fold"],"seed":row["seed"],
                             "regime":name,"sessions":int(mask.sum()),"cash":float(weights[mask,-1].mean()),
                             "defensive_weight":float(weights[mask,2:].sum(axis=1).mean()),
                             "rebalance_rate":float(fills[mask].mean()),"no_trade":float((intensity[mask]==0).mean()),
                             "allocation":dict(zip(fold.history.columns.get_level_values(0).unique().tolist()+["USD"],
                                                   weights[mask].mean(axis=0).tolist()))})
    write(output/"decision-regimes.json",findings)


def read_json(path):
    return json.loads(path.read_text())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=OUTPUT)
    parser.add_argument("--audit-only",action="store_true")
    options = parser.parse_args()
    audit(options.directory)
    if not options.audit_only:
        paired(options.directory)
        behavior(options.directory)

"""Chronological, cross-basket and augmentation feasibility diagnostics."""
from collections import Counter
import json

import numpy as np

from cryptorl.etf.data import DEFAULT, digest, write
from cryptorl.paths import ROOT
from portfoliorl.v2.features import WARMUP, market
from portfoliorl.v6.study import OUTPUT as V6, integrity
from portfoliorl.v7.data import auxiliary_for_fold, block_path, calendar, verified
from portfoliorl.v7.environment import REGIMES, regimes, start_weights
from portfoliorl.v7.training import SYNTHETIC_PATHS, SYNTHETIC_SEED, fold_map


def protection():
    protected = integrity()
    protected["v6"] = {str(p.relative_to(V6)):digest(p) for p in sorted(V6.rglob("*"))
                       if p.is_file() and not p.name.startswith(".")}
    manifest = ROOT/"docs/dataset-split-manifest.json"
    spec = json.loads(manifest.read_text())["partitions"]["test"]
    bitcoin = ROOT/"data/kraken_btc_usd_1h/splits"/spec["file"]
    checksum = digest(bitcoin)
    if checksum != spec["sha256"]:
        raise ValueError("Sealed Bitcoin partition hash differs")
    protected["bitcoin"] = checksum
    protected["etf_inputs"] = {name:digest(DEFAULT/name) for name in ("train.csv","development.csv","dataset.json")}
    return protected


def market_stats(frame):
    close = frame.xs("close",axis=1,level=1)
    opens = frame.xs("open",axis=1,level=1)
    returns = close.pct_change().iloc[1:]
    rolling = returns.rolling(20).std().dropna()
    regimes_by_day = regimes(frame)[WARMUP:]
    boundaries = np.r_[0,np.flatnonzero(regimes_by_day[1:]!=regimes_by_day[:-1])+1,len(regimes_by_day)]
    return {"return_quantiles":returns.quantile([.01,.05,.5,.95,.99]).to_numpy().tolist(),
            "annualized_volatility":(returns.std()*np.sqrt(252)).tolist(),
            "rolling_volatility_quantiles":(rolling.quantile([.1,.5,.9])*np.sqrt(252)).to_numpy().tolist(),
            "correlations":returns.corr().to_numpy().tolist(),
            "overnight_intraday_correlation":[float((opens[c]/close[c].shift()-1).corr(close[c]/opens[c]-1)) for c in close],
            "autocorrelation":[float(returns[c].autocorr()) for c in close],
            "regime_counts":dict(zip(REGIMES,np.bincount(regimes_by_day,minlength=len(REGIMES)).tolist())),
            "regime_duration_quantiles":np.quantile(np.diff(boundaries),[.1,.5,.9,.99]).tolist(),
            "max_drawdowns":(1-close/close.cummax()).max().tolist()}


def sampling(frame):
    labels = regimes(frame)
    data = {}
    for length in (63,126,252,504):
        starts = np.arange(WARMUP,len(frame)-length)
        exposure = np.zeros(len(frame))
        for start in starts:
            exposure[start:start+length] += 1/len(starts)
        natural = exposure[WARMUP:-1]
        data[str(length)] = {"valid_starts":len(starts),"first_start":str(frame.index[starts[0]].date()),
                             "last_start":str(frame.index[starts[-1]].date()),
                             "mean_overlap_sessions_of_two_independent_episodes":float(exposure@exposure),
                             "session_probability_quantiles":np.quantile(natural,[0,.1,.5,.9,1.]).tolist(),
                             "expected_natural_session_regimes":dict(zip(REGIMES,
                                 (np.bincount(labels,weights=exposure,minlength=len(REGIMES))/length).tolist())),
                             "start_regimes": {str(weight):dict(zip(REGIMES,np.bincount(labels[starts],
                                 weights=start_weights(labels[starts],weight),minlength=len(REGIMES)).tolist()))
                                 for weight in (0.,.5,1.)}}
    return data


def bootstrap_audit(frame, block):
    rng = np.random.default_rng(SYNTHETIC_SEED+block)
    reference = np.concatenate([market_stats(frame.iloc[i:i+540])["max_drawdowns"]
                                for i in range(0,len(frame)-539,20)])
    summaries = []
    bad = []
    for index in range(SYNTHETIC_PATHS):
        path,pick = block_path(frame,block,rng)
        stats = market_stats(path)
        data = path.to_numpy().reshape(len(path),4,5)
        if not (np.isfinite(data).all() and (data>0).all() and
                (data[:,:,1]>=data[:,:,[0,3]].max(axis=2)).all() and
                (data[:,:,2]<=data[:,:,[0,3]].min(axis=2)).all() and
                np.isfinite(market(path,()).iloc[WARMUP:].to_numpy()).all()):
            bad.append(index)
        summaries.append(stats)
    real = market_stats(frame)
    pooled = {key:np.quantile([row[key] for row in summaries],[.1,.5,.9],axis=0).tolist()
              for key in real if key!="regime_counts"}
    pooled["regime_counts"] = dict(sum((Counter(row["regime_counts"]) for row in summaries),Counter()))
    volatility_ratio = np.asarray(pooled["annualized_volatility"][1])/real["annualized_volatility"]
    corr_difference = float(np.max(np.abs(np.asarray(pooled["correlations"][1])-real["correlations"])))
    tails = np.asarray(pooled["return_quantiles"][1])[[0,-1]]
    tail_ratio = np.abs(tails/np.asarray(real["return_quantiles"])[[0,-1]])
    drawdown_ratio = np.median(pooled["max_drawdowns"][1])/np.median(reference)
    # Tolerances describe the path class, including expected episode-to-episode dispersion.
    passes = not bad and ((.7<volatility_ratio)&(volatility_ratio<1.3)).all() and corr_difference<.22 and (
        (.65<tail_ratio)&(tail_ratio<1.45)).all() and .5<drawdown_ratio<1.8
    return {"passes":bool(passes),"failed_paths":bad,"pool_quantiles":pooled,
            "volatility_ratio":volatility_ratio.tolist(),"maximum_correlation_error":corr_difference,
            "tail_ratio":tail_ratio.tolist(),"drawdown_ratio":float(drawdown_ratio),
            "historical_window_drawdown_quantiles":np.quantile(reference,[.1,.5,.9]).tolist()}


def audit(output):
    directory = output/"data"
    expanded = verified(directory,"earlier")
    auxiliary = verified(directory,"auxiliary")
    result = {}
    for name,fold in fold_map().items():
        frame = fold.train
        if not frame.index.equals(calendar(frame.index[0],frame.index[-1])):
            raise ValueError("Frozen archive has unsupported training gaps")
        data = {**fold.spec(),"warmup":WARMUP,"eligible_decisions":len(frame)-WARMUP-1,
                "contiguous_market_periods":1,"market":market_stats(frame),"samplers":sampling(frame)}
        if expanded is not None:
            import pandas as pd
            combined = pd.concat((expanded,frame))
            if not combined.index.equals(calendar(combined.index[0],combined.index[-1])):
                raise ValueError("Expanded archive has unsupported training gaps")
            data["expanded"] = {"rows":len(combined),"earliest":str(combined.index[0].date()),
                                "eligible_decisions":len(combined)-WARMUP-1,"market":market_stats(combined)}
        if auxiliary is not None:
            aux = auxiliary_for_fold(auxiliary,frame)
            base_returns = frame.xs("close",axis=1,level=1).pct_change()
            aux_returns = aux.xs("close",axis=1,level=1).pct_change()
            data["auxiliary"] = {"sessions":len(aux),"eligible_decisions":len(aux)-WARMUP-1,
                                 "first":str(aux.index[0].date()),"last":str(aux.index[-1].date()),
                                 "slot_return_correlations":base_returns.corrwith(aux_returns).tolist(),
                                 "market":market_stats(aux)}
        data["synthetic"] = {str(block):bootstrap_audit(frame,block) for block in (20,60,126)}
        result[name] = data
    write(output/"historical-audit.json",result)
    return result

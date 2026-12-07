"""Purged, expanding-window forecasts issued after close and before next open."""
from dataclasses import dataclass
from time import perf_counter,process_time

import numpy as np
import pandas as pd

from cryptorl.etf.data import digest,write
from portfoliorl.v2.features import market
from portfoliorl.v7.data import verified
from portfoliorl.v8.training import fold_map

TARGETS = {
    "return5":("return",5),"return20":("return",20),"return60":("return",60),
    "direction5":("binary",5),"direction20":("binary",20),
    "risk5":("risk",5),"risk20":("risk",20),"downside20":("downside",20),
    "relative20":("relative",20),"relative60":("relative",60),
    "leader20":("binary",20),"loss20":("binary",20),
}
MODELS = {"pooled10":("pooled",10.),"pooled100":("pooled",100.),
          "pooled500":("pooled",500.),"separate100":("separate",100.)}
BLOCKS = (("2007-01-01","2008-01-01"),("2008-01-01","2009-01-01"),("2009-01-01","2010-01-01"))
MIN_TRAIN = 210
SEED = 902
ASSETS = ("SPY","QQQ","TLT","GLD")


def expit(x):
    return 1/(1+np.exp(-np.clip(x,-60,60)))


def rankdata(x):
    _,inverse,counts = np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[inverse]


@dataclass
class Data:
    dates: pd.DatetimeIndex
    features: np.ndarray
    targets: dict
    baselines: dict
    regime: np.ndarray


def dataset(frame):
    if tuple(frame.columns.get_level_values(0).unique())!=ASSETS:
        raise ValueError("Predictive asset order changed")
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("Predictive market chronology changed")
    original = market(frame,()).to_numpy().reshape(len(frame),4,10)
    close = frame.xs("close",axis=1,level=1)
    opened = frame.xs("open",axis=1,level=1)
    log = np.log(close).diff()
    rv = {h:np.sqrt(log.pow(2).rolling(h).mean()*252) for h in (5,20,60)}
    down = np.sqrt(log.clip(upper=0).pow(2).rolling(20).mean()*252)
    more = [np.log(rv[h].clip(lower=.005)).to_numpy() for h in (5,20,60)]
    more += [np.log(down.clip(lower=.005)).to_numpy(),(close/close.rolling(60).max()-1).to_numpy(),
             np.log(close).diff(20).diff(20).to_numpy()]
    features = np.concatenate((original,np.stack(more,axis=-1)),axis=-1)
    next_intraday = np.log(close.shift(-1)/opened.shift(-1))
    labels,baselines = {},{}
    for name,(kind,h) in TARGETS.items():
        forward = close.shift(-h)/opened.shift(-1)-1
        momentum = close.pct_change(h,fill_method=None)
        relative = lambda x:x.sub(x.mean(axis=1),axis=0)
        if kind in ("return","relative"):
            labels[name] = forward if kind=="return" else relative(forward)
            baselines[name] = {"zero":np.zeros_like(close),"momentum":(momentum if kind=="return" else relative(momentum)).to_numpy()}
        elif kind=="binary":
            if name=="leader20":
                target = forward.eq(forward.max(axis=1),axis=0)
            elif name=="loss20":
                target = forward < -.05
            else:
                target = forward > 0
            labels[name] = target.astype(float).where(forward.notna())
            baselines[name] = {}
        else:
            transform = (lambda x:x.clip(upper=0).pow(2)) if kind=="downside" else (lambda x:x.pow(2))
            forward_squares = transform(log).rolling(h).sum().shift(-h)-transform(log.shift(-1))+transform(next_intraday)
            labels[name] = np.sqrt(forward_squares.clip(lower=0)*252/h)
            historical = down if kind=="downside" else rv[h]
            ew = np.sqrt(transform(log).ewm(halflife=max(3,h/2),adjust=False).mean()*252)
            baselines[name] = {"historical_risk":historical.to_numpy(),"ewma":ew.to_numpy()}
    regime = np.where(close.SPY.pct_change(20)<0,"down","up")
    return Data(frame.index,features,{k:v.to_numpy() for k,v in labels.items()},baselines,regime)


def eligible(data,cutoff,horizon,validation_end=None):
    """Use a strict pre-cutoff latest maturity even for a close-time refit."""
    slots = np.arange(len(data.dates))
    before = data.dates.searchsorted(pd.Timestamp(cutoff))
    last = before if validation_end is None else min(before,data.dates.searchsorted(pd.Timestamp(validation_end)))
    return slots[(slots+horizon<last)&np.isfinite(data.features).all(axis=(1,2))]


def pooled(features):
    assets = np.broadcast_to(np.eye(4),(len(features),4,4))
    return np.concatenate((features,assets),axis=-1).reshape(len(features)*4,-1)


def train_one(x,y,penalty,binary):
    center,scale = x.mean(axis=0),x.std(axis=0).clip(min=1e-7)
    xs = np.column_stack((np.ones(len(x)),(x-center)/scale))
    weights = np.r_[0.,np.full(xs.shape[1]-1,penalty)]
    if binary:
        frequency = (y.sum()+.5)/(len(y)+1)
        beta = np.zeros(xs.shape[1])
        beta[0] = np.log(frequency/(1-frequency))
        if np.all(y==y[0]):
            return center,scale,beta
        def objective(coefficients):
            z = xs@coefficients
            return (np.logaddexp(0,z)-y*z).sum()+.5*np.dot(weights*coefficients,coefficients)
        for _ in range(40):
            probability = expit(xs@beta)
            curvature = (probability*(1-probability)).clip(min=1e-8)
            step = np.linalg.solve(xs.T@(xs*curvature[:,None])+np.diag(weights),
                                   xs.T@(probability-y)+weights*beta)
            current = objective(beta)
            while objective(beta-step)>current+1e-10:
                step *= .5
            beta -= step
            if abs(step).max()<1e-7:
                break
        else:
            raise ValueError("Predictor logistic solver failed to converge")
    else:
        beta = np.linalg.solve(xs.T@xs+np.diag(weights),xs.T@y)
    return center,scale,beta


def forecast(data,target,model,fit_date,predict_index):
    kind,h = TARGETS[target]
    ids = eligible(data,fit_date,h)
    if len(ids)<MIN_TRAIN:
        raise ValueError("Insufficient fully matured training observations")
    x = data.features
    y = data.targets[target]
    binary = kind=="binary"
    volatility = kind in ("risk","downside")
    style,penalty = MODELS[model]
    train = np.log(y[ids].clip(min=.005)) if volatility else y[ids]
    payload = []
    if style=="pooled":
        payload.append(train_one(pooled(x[ids]),train.flatten(),penalty,binary))
    else:
        payload.extend(train_one(x[ids,j],train[:,j],penalty,binary) for j in range(4))
    def predict(inputs):
        if style=="pooled":
            center,scale,beta = payload[0]
            z = (beta[0]+((pooled(inputs)-center)/scale)@beta[1:]).reshape(-1,4)
        else:
            z = np.column_stack([b[0]+((inputs[:,j]-c)/s)@b[1:] for j,(c,s,b) in enumerate(payload)])
        if binary:
            return expit(z).clip(1e-5,1-1e-5)
        if volatility:
            return np.exp(z).clip(.005,3)
        return z
    predictions = predict(x[predict_index])
    metadata = {"fit_date":str(pd.Timestamp(fit_date).date()),"train_first":str(data.dates[ids[0]].date()),
                "latest_training_feature":str(data.dates[ids[-1]].date()),
                "latest_label_maturity":str(data.dates[ids[-1]+h].date()),"sessions":len(ids),
                "prediction_first":str(data.dates[predict_index[0]].date()),"prediction_last":str(data.dates[predict_index[-1]].date()),
                "model":model,"target":target}
    import hashlib
    metadata["training_sha256"] = hashlib.sha256(x[ids].tobytes()+y[ids].tobytes()).hexdigest()
    metadata["coefficients_sha256"] = hashlib.sha256(b"".join(v.tobytes() for params in payload for v in params)).hexdigest()
    historical = y[ids].mean(axis=0)
    return predictions,np.broadcast_to(historical,predictions.shape).copy(),metadata


def schedule(data,target,model,first,last,frozen_at=None):
    ids = np.flatnonzero((data.dates>=pd.Timestamp(first))&(data.dates<=pd.Timestamp(last)))
    groups = {}
    for i in ids:
        day = data.dates[i]
        frozen = frozen_at is not None and day>=pd.Timestamp(frozen_at)
        key = ("frozen",str(pd.Timestamp(frozen_at).date())) if frozen else ("month",str(day.to_period("M")))
        groups.setdefault(key,[]).append(i)
    prediction,base,metadata = [],[],[]
    for (method,key),slots in groups.items():
        slots = np.asarray(slots)
        cutoff = key if method=="frozen" else data.dates[slots[0]]
        pred,prior,record = forecast(data,target,model,cutoff,slots)
        prediction.append(pred)
        base.append(prior)
        metadata.append(record)
    return ids,np.concatenate(prediction),np.concatenate(base),metadata


def score(target,y,p):
    kind,_ = TARGETS[target]
    error = y-p
    corr = lambda a,b:float(np.corrcoef(a,b)[0,1]) if a.std() and b.std() else None
    f,g = y.flatten(),p.flatten()
    def ranks(a):
        return (a[:,:,None]>a[:,None,:]).sum(axis=2)+.5*(a[:,:,None]==a[:,None,:]).sum(axis=2)
    a,b = (ranks(v)-(v.shape[1]/2) for v in (y,p))
    denom = np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
    rank_ic = np.divide((a*b).sum(axis=1),denom,out=np.zeros(len(y)),where=denom>0)
    stat = {"n_sessions":len(y),"mae":float(np.abs(error).mean()),"rmse":float(np.sqrt((error**2).mean())),
            "mean_prediction":float(p.mean()),"mean_actual":float(y.mean()),
            "pearson":corr(f,g),"spearman":corr(rankdata(f),rankdata(g)),
            "mean_rank_ic":float(rank_ic.mean()),
            "prediction_std":float(p.std()),
            "mean_absolute_prediction_change":float(np.abs(np.diff(p,axis=0)).mean()) if len(p)>1 else None}
    if kind=="binary":
        q = p.clip(1e-6,1-1e-6)
        pos = f==1
        auc = (rankdata(g)[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*(~pos).sum()) if pos.any() and (~pos).any() else None
        stat.update(brier=float((error**2).mean()),log_loss=float(-(y*np.log(q)+(1-y)*np.log1p(-q)).mean()),
                    roc_auc=float(auc) if auc is not None else None,
                    calibration=[{"count":int(mask.sum()),"prediction":float(g[mask].mean()),"actual":float(f[mask].mean())}
                                 for edges in zip(np.linspace(0,1,6)[:-1],np.linspace(0,1,6)[1:])
                                 if (mask:=(g>=edges[0])&(g<edges[1])).any()])
    elif kind in ("risk","downside"):
        variance = p.clip(min=.005)**2
        stat["qlike"] = float((y*y/variance+np.log(variance)).mean())
        stat["risk_by_forecast_quartile"] = [[float(g[i].mean()),float(f[i].mean())] for i in np.array_split(np.argsort(g),4)]
    else:
        stat["directional_accuracy"] = float(np.mean((y>0)==(p>0)))
    return stat


def loss(target,y,p):
    kind,_ = TARGETS[target]
    if kind in ("risk","downside"):
        v = p.clip(min=.005)**2
        return (y*y/v+np.log(v)).mean(axis=1)
    return ((y-p)**2).mean(axis=1)


def interval(difference,horizon):
    rng = np.random.default_rng(SEED+horizon)
    block = max(20,horizon)
    n = len(difference)
    starts = rng.integers(n,size=(400,(n+block-1)//block))
    picks = (starts[:,:,None]+np.arange(block))%n
    return np.quantile(difference[picks.reshape(400,-1)[:,:n]].mean(axis=1),[.05,.95]).tolist()


def select_models(data):
    selected,results = {},{}
    for target,(_,h) in TARGETS.items():
        contests = {}
        for model in MODELS:
            runs,gaps = [],[]
            for first,end in BLOCKS:
                # Purge the final horizon of the validation block as well as all immature fit labels.
                last = data.dates[data.dates.searchsorted(end)-h-1]
                i,p,prior,_ = schedule(data,target,model,first,last)
                y = data.targets[target][i]
                comparators = {k:v[i] for k,v in data.baselines[target].items()}
                comparators["historical_mean"] = prior
                baseline = min(comparators,key=lambda k:loss(target,y,comparators[k]).mean())
                diff = loss(target,y,comparators[baseline])-loss(target,y,p)
                gaps.append(diff)
                prediction = score(target,y,p)
                baseline_scores = {key:score(target,y,value) for key,value in comparators.items()}
                benchmark = baseline_scores["zero" if "zero" in baseline_scores else baseline]
                prediction["oos_r2"] = 1-prediction["rmse"]**2/benchmark["rmse"]**2
                runs.append({"period":first[:4],"prediction":prediction,"baselines":baseline_scores,
                             "strongest_comparator":baseline,"mean_loss_gain":float(diff.mean()),
                             "gain_interval_90":interval(diff,h),
                             "by_asset":{a:score(target,y[:,j:j+1],p[:,j:j+1]) for j,a in enumerate(ASSETS)},
                             "by_regime":{mode:score(target,y[mask],p[mask]) for mode in ("up","down")
                                          if (mask:=data.regime[i]==mode).sum()>=8}})
            pooled_gain = float(np.concatenate(gaps).mean())
            wins = sum(r["mean_loss_gain"]>0 for r in runs)
            rank_ic = float(np.mean([r["prediction"]["mean_rank_ic"] for r in runs]))
            # For risk, useful cross-asset ranking and comparable loss across a majority of blocks
            # support a controlled RL screen. Other groups require positive loss gain and two wins.
            qualifies = pooled_gain>0 and wins>=2 and (not target.startswith("relative") or rank_ic>0)
            contests[model] = {"blocks":runs,"mean_loss_gain":pooled_gain,"positive_blocks":wins,
                               "mean_rank_ic":rank_ic,"qualified":qualifies,
                               "pooled_gain_interval_90":interval(np.concatenate(gaps),h)}
        winners = [name for name in contests if contests[name]["qualified"]]
        if winners:
            selected[target] = max(winners,key=lambda k:(contests[k]["mean_loss_gain"],k))
        results[target] = contests
    return selected,results


def prepare(output,earlier_directory):
    clock,cpu = perf_counter(),process_time()
    earlier = verified(earlier_directory,"earlier")
    if earlier is None:
        raise ValueError("Verified pre-2010 predictor history is required to retain the original RL episode dates")
    splits = fold_map()
    pre = dataset(earlier)
    selected,validation = select_models(pre)
    write(output/"predictor-validation.json",{"selection":selected,"results":validation})
    cache = {}
    for name,fold in splits.items():
        combined = dataset(pd.concat((earlier,fold.history)))
        archive = {}
        metadata = {}
        for target,model in selected.items():
            idx,p,prior,fits = schedule(combined,target,model,fold.history.index[0],fold.history.index[-1],
                                         frozen_at=fold.train.index[-1])
            archive[target] = p
            baseline_name = ("ewma" if TARGETS[target][0] in ("risk","downside") else "historical_mean")
            archive[f"baseline__{target}"] = combined.baselines[target][baseline_name][idx] if baseline_name!="historical_mean" else prior
            metadata[target] = fits
        file = output/f"{name}-predictions.npz"
        np.savez_compressed(file,dates=fold.history.index.strftime("%Y-%m-%d").to_numpy(dtype=str),**archive)
        cache[name] = {"sha256":digest(file),"fits":metadata,"first":str(fold.history.index[0].date()),
                       "last":str(fold.history.index[-1].date()),"frozen_from":str(fold.train.index[-1].date())}
    write(output/"prediction-manifest.json",{"folds":cache,"earlier_sha256":digest(earlier_directory/"earlier.csv"),
                                             "selection":selected,"cpu_seconds":process_time()-cpu,"wall_seconds":perf_counter()-clock})
    print("Qualified predictor targets",selected,flush=True)

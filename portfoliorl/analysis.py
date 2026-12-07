"""Read-only attribution and regime diagnostics from frozen daily replay."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cryptorl.etf.data import DEFAULT


def read(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def diagnostics(records, symbols):
    dates = pd.to_datetime([row["date"] for row in records])
    closes = np.array([row["close"] for row in records])
    opens = np.array([row["open"] for row in records])
    shares = np.array([row["shares"] for row in records])
    old_shares = np.vstack([np.zeros(len(symbols)), shares[:-1]])
    previous_close = np.vstack([opens[0], closes[:-1]])
    overnight = old_shares * (opens-previous_close)
    intraday = shares * (closes-opens)
    attrib = pd.DataFrame(overnight+intraday, columns=symbols, index=dates)
    attrib["USD"] = 0.
    attrib["Costs"] = [-row["costs"] for row in records]
    equity = np.array([10000., *[row["equity"] for row in records]])
    np.testing.assert_allclose(attrib.sum(axis=1), np.diff(equity), rtol=0, atol=1e-7)
    holdings = pd.DataFrame([row["weights"] for row in records], columns=[*symbols,"USD"], index=dates)
    prior_cash = np.array([10000., *[row["cash"] for row in records[:-1]]])
    pretrade_value = (opens*old_shares).sum(axis=1)+prior_cash
    events = pd.DataFrame({
        "net_return": equity[1:]/equity[:-1]-1,
        "rebalance": [bool(row["trades"]) for row in records],
        "intensity": [row["intensity"] for row in records],
        "turnover": [row["turnover"] for row in records],
        "costs": [row["costs"] for row in records],
        "gross_notional": [row["turnover"]*value for row,value in zip(records,pretrade_value)],
        "equity": equity[1:],
    }, index=dates)
    events["attempted_without_fill"] = events.intensity.gt(0) & ~events.rebalance
    previous_equity = pd.Series(equity[:-1],index=dates)
    annual = []
    for year, group in events.groupby(events.index.year):
        start = previous_equity.loc[group.index[0]]
        marks = np.r_[start,group.equity.to_numpy()]
        annual.append({"year": int(year), "return": group.equity.iloc[-1]/start-1,
                       "max_drawdown": (1-marks/np.maximum.accumulate(marks)).max(),
                       "rebalances": int(group.rebalance.sum()), "rebalances_per_month": group.rebalance.mean()*21,
                       "zero_intensity": group.intensity.eq(0).mean(), "zero_fills": 1-group.rebalance.mean(),
                       "turnover": group.turnover.sum(), "costs": group.costs.sum(),
                       **holdings.loc[group.index].mean().to_dict()})
    price = pd.DataFrame(closes,index=dates,columns=symbols)
    equities = [symbol for symbol in ("SPY","QQQ") if symbol in symbols] or list(symbols)
    daily = price[equities].pct_change().mean(axis=1)
    trend = (1+daily).rolling(20).apply(np.prod,raw=True).sub(1).shift()
    volatility = daily.rolling(20).std().mul(np.sqrt(252)).shift()
    regimes = {"Rising equity":trend.gt(.02), "Falling equity":trend.lt(-.02),
               "High volatility":volatility.ge(.20), "Low volatility":volatility.lt(.12)}
    for symbol in ("TLT","GLD"):
        if symbol in symbols:
            before = price[symbol].pct_change(20).shift()
            regimes.update({f"{symbol} rising": before.gt(.02),f"{symbol} falling":before.lt(-.02)})
    regime = [{"regime":k,"sessions":int(mask.sum()),"rebalance_rate":events.loc[mask,"rebalance"].mean(),
               "zero_intensity":events.loc[mask,"intensity"].eq(0).mean(),
               "turnover_per_session":events.loc[mask,"turnover"].mean(),
               **holdings.loc[mask].mean().to_dict()} for k,mask in regimes.items() if mask.any()]
    major = events.turnover.ge(.25)
    major_context = {"major_sessions":int(major.sum()),
                     "mean_trailing_equity_return_major":trend[major].mean(),
                     "mean_trailing_equity_return_other":trend[~major].mean(),
                     "mean_trailing_volatility_major":volatility[major].mean(),
                     "mean_trailing_volatility_other":volatility[~major].mean()}
    observed = [row["action"][-1] for row in records if row.get("action") is not None]
    return {"annual":pd.DataFrame(annual), "regime":pd.DataFrame(regime), "contribution":attrib,
            "allocation":holdings, "events":events, "major":major_context,
            "observed_signal":np.asarray(observed)}


def cohort(root=DEFAULT, cost=1):
    universe = json.loads((root/"freeze.json").read_text())["universe"]
    summary = json.loads((root/"final/results.json").read_text())
    results = {}
    for name in [*summary["models"], *summary["benchmarks"]]:
        data = read(root/"final"/f"{name}-{cost}.json.gz")
        results[name] = diagnostics(data["replay"], universe)
    return summary, results

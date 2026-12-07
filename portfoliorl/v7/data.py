"""Date-bounded actual ETF acquisition and causal synthetic training paths."""
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import exchange_calendars as xc
import numpy as np
import pandas as pd

from cryptorl.etf.data import COLUMNS, DEFAULT, UNIVERSE, digest, load, parse, write
from portfoliorl.v2.features import WARMUP

AUX = ("VTI", "IWF", "EDV", "IAU")
INCEPTION = dict(zip((*UNIVERSE, *AUX), (
    "1993-01-22", "1999-03-10", "2002-07-22", "2004-11-18",
    "2001-05-24", "2000-05-22", "2007-12-06", "2005-01-21")))
ROLES = ("broad US equity", "equity growth", "long-duration US Treasury", "physical gold")
ORIGINAL_START, AUX_START = "2004-11-18", "2009-01-02"
SEAM_TOLERANCE = 0.0007


def calendar(start, end):
    return xc.get_calendar("XNYS", start=start, end=end).sessions.tz_localize(None)


def acquire(output):
    output.mkdir(parents=True, exist_ok=True)
    frozen = load(DEFAULT, "train")
    provenance = {"provider": "Yahoo Finance chart", "original_archive_sha256": digest(DEFAULT/"train.csv"),
                  "inception": INCEPTION, "auxiliary_roles": dict(zip(AUX, ROLES)), "datasets": {}}
    for name, symbols, start, end in (
        ("earlier", UNIVERSE, ORIGINAL_START, "2012-01-01"),
        ("auxiliary", AUX, AUX_START, "2019-01-01"),
    ):
        expected = calendar(start, pd.Timestamp(end)-pd.Timedelta(days=1))
        assets, sources = {}, {}
        try:
            for symbol in symbols:
                params = urlencode({"period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
                                    "period2": int(pd.Timestamp(end, tz="UTC").timestamp()),
                                    "interval": "1d", "events": "div,splits,capitalGains"})
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?{params}"
                path = output/(f"{symbol}.json" if name == "earlier" else f"{symbol}-{start}.json")
                if not path.exists():
                    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as response:
                        body = json.load(response)
                    write(path, body)
                frame, actions = parse(json.loads(path.read_text()), symbol)
                if not frame.index.equals(expected) or frame.index.min() < pd.Timestamp(INCEPTION[symbol]):
                    raise ValueError(f"{symbol} unexpected sessions {frame.index.difference(expected).tolist()} "
                                     f"or missing sessions {expected.difference(frame.index).tolist()}")
                diagnostics = {}
                if name == "earlier":
                    overlap = frame.index.intersection(frozen.index)
                    local = frozen[symbol].loc[overlap, list(COLUMNS[:4])]
                    vendor = frame.loc[overlap, list(COLUMNS[:4])]
                    ratio = float((local.close/vendor.close).median())
                    diagnostics = {"overlap_sessions": len(overlap), "price_rebase_factor": ratio,
                                   "max_relative_ohlc_error": float((local/(vendor*ratio)-1).abs().max().max()),
                                   "max_absolute_close_return_error": float(
                                       (vendor.close.pct_change()-local.close.pct_change()).abs().max()),
                                   "max_relative_volume_difference": float(
                                       (frame.volume.loc[overlap]/frozen[symbol].volume.loc[overlap]-1).abs().max())}
                    if diagnostics["max_relative_ohlc_error"] > SEAM_TOLERANCE:
                        raise ValueError(f"{symbol} archived overlap inconsistent {diagnostics}")
                    frame.loc[:, list(COLUMNS[:4])] *= ratio
                    frame = frame.loc[frame.index < frozen.index.min()]
                assets[symbol] = frame
                sources[symbol] = {"url": url, "sha256": digest(path), "actions": actions,
                                   "median_daily_close_times_volume_usd_adjusted": float((frame.close*frame.volume).median()),
                                   **diagnostics}
            data = pd.concat(assets, axis=1)
            path = output/f"{name}.csv"
            data.to_csv(path, index_label="session")
            provenance["datasets"][name] = {"sha256": digest(path), "rows": len(data), "sources": sources,
                                            "first": str(data.index[0].date()), "last": str(data.index[-1].date())}
        except (OSError, ValueError, KeyError) as error:
            provenance["datasets"][name] = {"error": str(error), "sources": sources}
        write(output/"provenance.json", provenance)


def verified(directory, name):
    manifest = json.loads((directory/"provenance.json").read_text())["datasets"][name]
    if "error" in manifest:
        return None
    path = directory/f"{name}.csv"
    if digest(path) != manifest["sha256"]:
        raise ValueError(f"{name} data digest differs")
    for symbol, info in manifest["sources"].items():
        vendor = directory/(f"{symbol}.json" if name=="earlier" else f"{symbol}-{AUX_START}.json")
        if digest(vendor)!=info["sha256"]:
            raise ValueError(f"{symbol} archived vendor response digest differs")
    frame = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
    if (len(frame)!=manifest["rows"] or str(frame.index[0].date())!=manifest["first"] or
        str(frame.index[-1].date())!=manifest["last"] or frame.index.has_duplicates or
        not frame.index.is_monotonic_increasing):
        raise ValueError(f"{name} data dates differ from provenance")
    return frame


def auxiliary_for_fold(frame, train):
    if tuple(frame.columns.get_level_values(0).unique()) != AUX:
        raise ValueError("Unexpected auxiliary asset roles")
    return frame.loc[frame.index <= train.index[-1]].rename(columns=dict(zip(AUX, UNIVERSE)), level=0)


def block_path(frame, block, rng, size=540):
    """Sample whole aligned bars relative to the previous close, then chain prices."""
    if len(frame) < size or not 1 <= block < len(frame):
        raise ValueError("Insufficient eligible training bars")
    assets = frame.columns.get_level_values(0).unique()
    bars = frame.to_numpy().reshape(len(frame), len(assets), 5)
    indices = []
    while len(indices) < size-1:
        start = int(rng.integers(1,len(frame)-block+1))
        indices.extend(range(start,start+block))
    pick = np.asarray(indices[:size-1])
    ratio = bars[pick, :, :4]/bars[pick-1, :, 3, None]
    initial = bars[0, :, 3]
    closes = initial*np.cumprod(ratio[:, :, 3],axis=0)
    prices = np.concatenate((initial[None,:],closes),axis=0)
    generated = np.empty((size,len(assets),5))
    generated[0] = bars[0]
    generated[1:,:,:4] = prices[:-1,:,None]*ratio
    generated[1:,:,4] = bars[pick,:,4]
    return pd.DataFrame(generated.reshape(size,-1),index=frame.index[:size],columns=frame.columns), pick


if __name__ == "__main__":
    import sys
    acquire(Path(sys.argv[1]))

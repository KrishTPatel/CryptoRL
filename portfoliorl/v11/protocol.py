"""Freeze the authorized V11 panel before parsing ETF reserve prices."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cryptorl.etf.data import DEFAULT,UNIVERSE,digest,write
from cryptorl.etf.evaluate import BENCHMARKS
from cryptorl.paths import ROOT
from portfoliorl.v2.protocol import PROMOTION,REWARD,SEEDS
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v4.training import MeasuredPPO
from portfoliorl.v8.training import ALGORITHMS
from portfoliorl.v10.inventory import protect as previous,read
from portfoliorl.v10.study import OUTPUT as V10

OUTPUT = ROOT/"runs/etf_v11/independent"
RESERVE = V2.parent/"reserved_2026"
AUTHORIZATION = ROOT.parent.parent.parent/".codex/attachments/344ba358-c0de-4378-96dd-19920afb0791/Pasted text.txt"
EXPECTED = {"start":"2026-01-01","end_exclusive":"2026-12-01","first":"2026-01-02",
            "last":"2026-11-30","sessions_per_symbol":229}


def now():
    return datetime.now(timezone.utc).isoformat()


def authorization(path,acknowledgment):
    if acknowledgment!="authorized-v11-etf-only":
        raise PermissionError("Explicit V11 ETF-only authorization is required")
    brief = path.read_text()
    if "authorizes one-time evaluation" not in brief or "The Bitcoin reserve must remain sealed." not in brief:
        raise PermissionError("The execution authorization does not match the V11 brief")
    return digest(path)


def verify_reserve(root):
    path = root/"manifest.json"
    sha = digest(path)
    manifest = read(path)
    if sha!=(root/"manifest.sha256").read_text().strip() or any(manifest.get(k)!=v for k,v in EXPECTED.items()):
        raise ValueError("Unregistered ETF reserve manifest")
    if set(manifest["files"])!={f"{s}.json" for s in UNIVERSE}:
        raise ValueError("ETF reserve universe differs")
    for name,value in manifest["files"].items():
        file = root/name
        if file.is_symlink() or digest(file)!=value:
            raise ValueError("Sealed asset payload digest differs")
    return manifest,sha


def protect():
    out = previous()
    out["v10"] = {str(p.relative_to(V10)):digest(p) for p in sorted(V10.rglob("*"))
                 if p.is_file() and not p.name.startswith(".")}
    out["frozen_protocol"] = {name:digest(DEFAULT/name) for name in ("freeze.json","freeze.sha256","test.csv")}
    return out


def ledger_metadata():
    paths = [DEFAULT/"paper.json",*sorted((DEFAULT/"paper_accounts").glob("B-*.json"))]
    result = {}
    for path in paths:
        d = read(path)
        # Only carry lifecycle metadata into the audit. Never inspect trade P/L or forecasts.
        pending = d.get("pending") or {}
        result[str(path.relative_to(ROOT))] = {"model":d["model"],"last_session":d["last_session"],
            "recorded_event_count":len(d.get("events",[])),"pending_decision_date":pending.get("decision_session"),
            "pending_fill_date":pending.get("date"),"freeze":d["freeze"],"sha256":digest(path)}
    if len(result)!=3:
        raise ValueError("Expected all three official ETF paper accounts")
    return result


def candidate_inventory(proposal):
    freeze_path = DEFAULT/"freeze.json"
    official = read(freeze_path)
    if digest(freeze_path)!=(DEFAULT/"freeze.sha256").read_text().strip():
        raise ValueError("Frozen V1 manifest digest differs")
    panel = []
    if proposal["v10_ensemble"] is not None or len(proposal["candidates"])!=3:
        raise ValueError("Unexpected V10 proposed primary panel")
    names = {"Official frozen V1 PPO cohort":"V1-frozen","PPO250":"PPO250","TQC100":"TQC100"}
    for cohort in proposal["candidates"]:
        name = names[cohort["name"]]
        budget = {"V1-frozen":25000,"PPO250":250880,"TQC100":100352}[name]
        if cohort["seeds"]!=list(SEEDS) or cohort["budget"]!=budget:
            raise ValueError("Unregistered V11 seed or budget")
        for seed in SEEDS:
            if name=="V1-frozen":
                key = f"B-{seed}-25000.zip"
                item = cohort["artifacts"][key]
                if official["checkpoint_digests"][key]!=item["sha256"]:
                    raise ValueError("V1 checkpoint registry mismatch")
                norm = official["normalizer"]
                norm_path = freeze_path
                algo = "PPO"
                cutoff = norm["last_fit"]
                history = "2019–2021 V1 development; 2022–2025 consumed registered test; policy also used in official paper operation"
                reward = official["reward"][key.removesuffix(".zip")]
            else:
                item = cohort["artifacts"][str(seed)]
                if item["fold"]!="2019-21" or item["seed"]!=seed:
                    raise ValueError("Unexpected archived fold or seed")
                norm_path = V10/"normalizers/2019-21.json"
                if digest(norm_path)!=cohort["normalizer_sha256"]:
                    raise ValueError("V4/V8 normalizer digest differs")
                norm = read(norm_path)
                algo = "PPO" if name=="PPO250" else "TQC"
                cutoff = norm["fit_through"]
                history = "2019–2021 chronological development; fold-specific checkpoint from locked V10 inventory"
                reward = list(REWARD)
            path = Path(item["path"] if name=="V1-frozen" else item["checkpoint"])
            if digest(path)!=item["sha256"] or cutoff!="2018-12-31" or list(reward)!=list(REWARD):
                raise ValueError("Candidate checkpoint, cutoff, or reward changed")
            norm_hash = hashlib.sha256(json.dumps(norm,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            if name=="V1-frozen" and norm_hash!=cohort["normalizer_sha256"]:
                raise ValueError("V1 normalizer digest differs")
            if len(norm["columns"])!=40 or len(norm["mean"])!=40 or (
                np.asarray(norm["scale"])<=0
            ).any():
                raise ValueError("Invalid normalizer")
            kind = MeasuredPPO if algo=="PPO" else ALGORITHMS["TQC"]
            model = kind.load(path,device="cpu")
            actual_budget = 25088 if name=="V1-frozen" else budget
            if (model.observation_space.shape!=(50,) or model.action_space.shape!=(6,) or model.num_timesteps!=actual_budget
                    or int(model.seed)!=seed or (algo=="TQC" and model.buffer_size!=100000)):
                raise ValueError("Loaded policy specification differs from authorized panel")
            panel.append({"cohort":name,"seed":seed,"algorithm":algo,"budget":budget,"actual_training_decisions":actual_budget,
                "replay_capacity":100000 if algo=="TQC" else None,
                "path":str(path),"sha256":item["sha256"],"training_first":"2010-01-04","training_last":cutoff,
                "normalizer_path":str(norm_path),"normalizer_container_sha256":digest(norm_path),"normalizer_sha256":norm_hash,
                "normalizer_fit_first":norm.get("fit_from","V1 fits all finite market-feature observations"),
                "normalizer":norm,"observation":"40 market features and ten portfolio values, 50 total",
                "action":"five projected allocation signals and one nonnegative intensity, exact Hold at signal <= 0",
                "reward":reward,"prior_evaluation":history,
                "training_environment":"original frozen V1 PortfolioEnv" if name=="V1-frozen" else "V2 Control ObservationEnv with 252-session common warm-up"})
    return panel


def freeze(output,brief,acknowledgment):
    authorization_digest = authorization(brief,acknowledgment)
    if (output/"consumption.json").exists():
        raise PermissionError("The ETF reserve has already been allocated to a financial evaluation")
    output.mkdir(parents=True,exist_ok=True)
    manifest,seal = verify_reserve(RESERVE)
    proposal_path = V10/"v11-proposed-protocol.json"
    proposal = read(proposal_path)
    torch.set_num_threads(1)
    candidates = candidate_inventory(proposal)
    ledger = ledger_metadata()
    before = protect()
    write(output/"before.json",before)
    audit = {"finding":"Eligible as an ETF strategy evaluation independent of documented model optimization, with known operational data overlap.",
             "A_operational_overlap":"All three ledgers were marked on 2026-12-04. Frozen paper execution requests a 420-calendar-day trailing daily history and trims at the completed decision session. Its window overlaps the sealed January–November 2026 dates. The ledger metadata contain zero recorded settled events in these current account files.",
             "B_model_development":"All nine candidate checkpoints and their fitted normalizers terminate on or before 2018-12-31. The original checkpoint selection and V4–V10 research used development dates through 2021. The 2022–2025 V1 test was consumed and supplies only historical indicator warm-up here. No evidence was found of reserve training, normalization, calibration, or selection.",
             "C_prior_financial_use":"No documented reserve strategy backtest or use of reserve outcomes in candidate selection was found in the preserved research protocols. Operational feature inference precludes calling this reserve completely untouched. The ledger metadata review does not claim that no historical monitoring occurred.",
             "material_contamination_detected":False,"official_ledger_metadata":ledger}
    write(output/"eligibility-audit.json",audit)
    protocol = {"phase":"V11 one-time ETF independent evaluation","frozen_at_utc":now(),
        "authorization_attachment_sha256":authorization_digest,"proposed_protocol_sha256":digest(proposal_path),
        "reserve_manifest_sha256":seal,"reserve_asset_sha256":manifest["files"],"eligibility":audit,
        "panel":candidates,"seeds":list(SEEDS),"universe":list(UNIVERSE),"calendar":"XNYS",**EXPECTED,
        "warmup":"Last 320 contiguous pre-reserve sessions from hash-sealed original V1 test bars, with no financial scoring or refitting. First decision is 2025-12-31 close. Verify complete calendar and prefix stability.",
        "corporate_actions":"Use registered Yahoo split-adjusted OHLC times adjusted-close/quoted-close distribution factor. Verify distribution/split event coverage and magnitudes, with relative tolerance 0.0005 for factor changes. No separate dividend cash booking. Reject unexplained factor discrepancies, nonpositive prices, invalid OHLC, missing or duplicate sessions. Never fill gaps.",
        "starting_equity":10000,"constraints":"long-only, no borrowing or short positions; unrestricted decisions and trading",
        "execution":"deterministic at prior completed close, fractional positions, next-open consolidated settlement and same-close marking",
        "standard_cost":{"fee":.00025,"slippage":.00025},"cost_multipliers":[0,1,2],
        "benchmarks":list(BENCHMARKS),"primary_metric":"mean of paired seed standard-cost annualized Sharpe ratios with zero cash yield",
        "secondary_metrics":["ending equity","net return","CAGR","double-cost Sharpe and return","Sortino","max drawdown","Calmar",
                             "annualized volatility","turnover","fees and slippage","learned Hold","allocation and attribution","timing diagnostics"],
        "success":{"primary_reference":"PPO250","challenger_gates":PROMOTION,
            "chronological_blocks":[76,76,77],"reference_benchmark":"Monthly equal weight",
            "reference_criteria":"Positive return in at least two of three seeds and cohort standard-cost CAGR and standard/double Sharpe at least those of monthly equal weight. Report all causal benchmark comparisons.",
            "classification":"Challengers meet if all nine existing gates pass. Reference meets if all its benchmark criteria pass. Positive mean net return and at least two positive seeds with unmet criteria is partial; otherwise fail."},
        "uncertainty":{"method":"paired circular moving-block bootstrap; same date indices and same market path across seeds and scenarios",
                       "block_length":20,"replicates":5000,"confidence":.95,"rng_seed":110229,"claims":"descriptive intervals, no significance declarations"},
        "timing_diagnostics":{"cost":1,"comparators":["static exposure","monthly exposure","static risk matched"],
                              "delays":[1,5],"shuffle_seeds":[117,371,812]},
        "attribution":"Prior shares times overnight close-to-open movement plus post-trade shares times open-to-close movement, per ETF. Cash yield is zero. Fees and slippage are negative contributions. Reconcile every daily change and the full ending equity.",
        "deviations_from_proposal":["Freeze 320 warm-up sessions and stop on unexplained seam adjustment changes.",
            "Specify paired circular bootstrap and a fixed reference-only monthly equal-weight hurdle since PPO250 cannot be compared with itself under challenger gates.",
            "Record confirmed overlap of the paper feature lookback and zero settled events in current ledger metadata. This changes wording, not candidate eligibility.",
            "No V10 ensemble passed; retain all three proposed cohorts and the three fixed seeds."],
        "on_failure":"Fail closed before replay if authorization, digests, clocks or eligibility fail. After start, retain explicit consumption marker and any output, and halt on discrepancies; no adaptive repairs, replacements, or reruns.",
        "no_research_after_reveal":"ETF reserve is consumed once any financial replay begins. No changes to models, checkpoints, selection or protocol. Do not evaluate the Bitcoin reserve."}
    file = output/"frozen-protocol.json"
    if file.exists():
        raise FileExistsError("V11 protocol already frozen")
    write(file,protocol)
    (output/"frozen-protocol.sha256").write_text(digest(file)+"\n")
    print("Frozen V11 protocol SHA-256",digest(file),flush=True)
    return protocol


def locked(output):
    path = output/"frozen-protocol.json"
    sha = digest(path)
    if sha!=(output/"frozen-protocol.sha256").read_text().strip():
        raise ValueError("Frozen protocol digest mismatch")
    return read(path),sha

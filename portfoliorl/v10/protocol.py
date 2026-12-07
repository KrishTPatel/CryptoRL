"""Record reserve provenance and a proposal only. No market payloads are loaded."""
import hashlib
import json

from cryptorl.etf.data import DEFAULT,digest,write
from cryptorl.paths import ROOT
from portfoliorl.v2.run import OUTPUT as V2
from portfoliorl.v10.inventory import read
from portfoliorl.v10.study import OUTPUT


def prepare(output=OUTPUT):
    freeze = read(DEFAULT/"freeze.json")
    reference = read(DEFAULT/"dataset.json")
    reserve = V2.parent/"reserved_2026"
    manifest = read(reserve/"manifest.json")
    audit = {"frozen_v1_normalizer_end":freeze["normalizer"]["last_fit"],
             "consumed_v1_test":reference["partitions"]["test"],
             "reserve_metadata":{key:manifest[key] for key in ("start","end_exclusive","first","last","sessions_per_symbol","overlap")},
             "reserve_manifest_sha256":digest(reserve/"manifest.json"),
             "development_inputs":"V4 and V8 inputs end before each archived fold begins. Original train/development prices stop in 2021. V10 acquired no market data.",
             "operational_overlap":"ETF paper execution is configured to acquire approximately 420 calendar days through each latest completed session. Its frozen normalizer is not refitted. The reserve manifest and V2 report disclose possible 2026 overlap with operational warm-up and monitoring. The sealed payload and ledger performance were not inspected. Exact overlap dates or counts are not established by this metadata audit.",
             "evidentiary_scope":"No documented reserve use in the candidate training, predictor fitting, normalization, or development rankings inspected. Operational overlap precludes presenting the reserve as pristine, globally unseen market data.",
             "source_paths":[str(ROOT/"cryptorl/etf/paper.py"),str(V2/"research-results.md"),str(reserve/"manifest.json")]}
    write(output/"reserve-provenance-audit.json",audit)
    sel = read(output/"selection.json")
    inv = read(output/"inventory.json")
    final_fold = "2019-21"
    seeds = (42,123,456)
    panel = [
       {"name":"Official frozen V1 PPO cohort","budget":25000,"seeds":list(seeds),
        "artifacts":{name:{"path":str(DEFAULT/"frozen"/name),"sha256":value}
                     for name,value in freeze["checkpoint_digests"].items()},
        "freeze_manifest_sha256":digest(DEFAULT/"freeze.json"),
        "normalizer_sha256":hashlib.sha256(json.dumps(freeze["normalizer"],sort_keys=True,
                                                     separators=(",",":")).encode()).hexdigest(),
        "normalizer_end":freeze["normalizer"]["last_fit"]},
    ]
    for label,budget in (("PPO250",250880),("TQC100",100352)):
        family = inv[final_fold]["families"][label]
        panel.append({"name":label,"budget":budget,"seeds":list(seeds),
                      "artifacts":{str(seed):family[str(seed)] for seed in seeds},
                      "normalizer_sha256":inv[final_fold]["normalizer_sha256"],
                      "training_last":inv[final_fold]["training"]["train_last"]})
    if sel["promoted"]:
        name = sel["promoted"][0]
        panel.append({"name":name,"profile":sel["options"][name],
                      "members_from":final_fold,"seeds":list(seeds)})
    proposal = {"status":"proposed only; no V11 market data loaded or execution performed",
                "candidates":panel,"v10_ensemble":sel["promoted"][0] if sel["promoted"] else None,
                "selection_rule":"Lock the three original seeds and listed checkpoints before accessing the reserve. Include only the highest early-ranked V10 ensemble that passed all gates, if one exists. No seed or checkpoint may be selected on reserve results.",
                "final_training":"No new training or seeds are required for the primary comparison. The three frozen cohorts share a 2018-12-31 training cutoff and use registered 50-input observations. Retain archived normalizers. Additional seeds are diagnostic only when a paired checkpoint exists for all arms. Any separately authorized full-history sensitivity must preregister a common cutoff and the same budgets before access, and never replace this panel after scoring.",
                "warmup":"Supply contiguous pre-reserve historical bars only to initialize causal indicators; retain frozen training normalizers. The first decision uses the last eligible pre-reserve close. Start every portfolio in cash at $10,000, then execute at the next open. Score only the registered 229 sessions. Do not score warm-up, and do not reset holdings at internal block boundaries.",
                "costs":{"multipliers":[0,1,2],"fee_standard":.00025,"slippage_standard":.00025,"accounting":"registered fractional long-only next-open execution with one authoritative ledger per policy or portfolio"},
                "benchmarks":["Cash","SPY buy and hold","QQQ buy and hold","Equal buy and hold","Monthly equal weight","Monthly 60-40","Monthly momentum"],
                "primary_metrics":["standard-cost Sharpe","standard-cost net return","CAGR","double-cost Sharpe and net return","maximum drawdown","worst prespecified chronological block Sharpe"],
                "secondary_metrics":["Sortino","Calmar","turnover","fees and slippage","hold and no-fill rates","risk exposure and allocations","retrospective timing diagnostics"],
                "success":"Compare against locked PPO250 using the existing numerical promotion thresholds. Use successively 76, 76 and 77 sessions for chronological consistency, with no strategy resets, and the original three matched seeds for seed consistency. The blocks share one market path and the seed comparisons do not increase the number of independent histories. Report every gate, block-aware paired uncertainty and passive benchmark performance. Avoid retuning after scores.",
                "reserve_eligibility":"Obtain V11 authorization first. Before loading data, verify sealed manifest and payload digests in a read-only workflow, log access and confirm span, dates, uniqueness, cutoff separation, and exact checkpoint and normalizer hashes. Reconcile documented possible prior operational warm-up before assigning independence status. Stop on unexplained integrity changes; do not refresh the reserve from another provider.",
                "operational_qualification":audit["operational_overlap"]}
    write(output/"v11-proposed-protocol.json",proposal)
    return proposal


if __name__=="__main__":
    prepare()

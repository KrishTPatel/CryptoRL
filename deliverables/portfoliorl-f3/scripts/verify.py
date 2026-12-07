"""Verify final package, protected archives and original financial sources."""
import argparse
import csv
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import mean

from PIL import Image

from audit import HERE, ROOT, R, dump, read, sha

sys.path.insert(0, str(ROOT))
from portfoliorl.v11.protocol import protect

args = argparse.ArgumentParser()
args.add_argument("--test-log", type=Path)
options = args.parse_args()
independent = R/"etf_v11/independent"
baseline_path = R/"etf_final/after.json"
baseline = read(baseline_path)
actual = protect()
actual["v11"] = {p.relative_to(independent).as_posix(): sha(p)
                 for p in sorted(independent.rglob("*")) if p.is_file() and not p.name.startswith(".")}
assert actual == baseline, [key for key in baseline if baseline[key] != actual.get(key)]
assert sha(independent/"frozen-protocol.json") == (independent/"frozen-protocol.sha256").read_text().strip()
assert len(actual["v1"]["paper"]) == 3

figures = read(HERE/"figure-inventory.json")
paths = {}
dimensions = {}
gallery = ["# Figure inventory", "", "| No. | Figure | Downloads |", "| ---: | --- | --- |"]
for fig in figures:
    assert fig["number"] == len(dimensions) + 1
    png, svg = fig["png"], fig["svg"]
    with Image.open(HERE/png) as raster:
        assert min(raster.size) >= 500 and raster.info["dpi"][0] > 230
        dimensions[png] = {"width": raster.width, "height": raster.height, "dpi": round(raster.info["dpi"][0])}
        raster.verify()
    assert "<svg" in (HERE/svg).read_text()[:1000]
    for item in fig["sources"]:
        path = ROOT/item["path"]
        if not path.is_file():
            path = HERE/item["path"]
        assert sha(path) == item["sha256"], path
        paths[path.relative_to(ROOT).as_posix()] = item["sha256"]
    gallery.append(f"| {fig['number']} | {fig['title']} | [PNG]({png}) · [SVG]({svg}) |")
assert len(dimensions) == 26
gallery += ["", "See the [figure provenance inventory](figure-inventory.json) for source paths and hashes.",
            "Figure 25 embeds the archived raster screenshots in its SVG."]
(HERE/"figure-index.md").write_text("\n".join(gallery)+"\n")

financial_path = independent/"financial-results.json"
financial = read(financial_path)["results"]
assert len(financial) == 48
cohorts = {"V1-frozen": ("10251.32", "2.51", "0.265", "14.97", "2.36"),
           "PPO250": ("10602.86", "6.03", "0.457", "13.21", "5.51"),
           "TQC100": ("10932.89", "9.33", "0.670", "11.73", "8.31"),
           "SPY buy and hold": ("10766.58", "7.67", "0.603", "11.46", "7.61")}
for name, expected in cohorts.items():
    def metric(column, cost=1):
        return mean(row["metrics"][column] for row in financial
                    if row["cohort"] == name and row["cost"] == cost)
    values = (metric("ending_equity"), metric("net_return")*100, metric("sharpe"),
              metric("max_drawdown")*100, metric("net_return", 2)*100)
    assert tuple(round(Decimal(str(v)), abs(Decimal(e).as_tuple().exponent)) for v, e in zip(values, expected)) == tuple(map(Decimal, expected)), (name, values)

source_index = read(HERE/"source-data/training-source-index.json")
for name in source_index:
    paths[name] = sha(ROOT/name)
for path in [baseline_path, *[independent/name for name in (
        "financial-results.json", "frozen-protocol.json", "frozen-protocol.sha256",
        "paired-bootstrap.json", "success-criteria.json", "eligibility-audit.json", "consumption.json")]]:
    paths[path.relative_to(ROOT).as_posix()] = sha(path)
dump(HERE/"data-provenance.json", {
    "path_base": "repository root",
    "source_sha256": dict(sorted(paths.items())),
    "financial_replays": [{"path": item["replay"], "sha256": item["sha256"]} for item in financial],
    "figure_to_source_map": "figure-inventory.json",
    "record_level_workload": ["source-data/training-ledger.csv", "source-data/evaluation-ledger.csv"],
    "implementation_specification": "source-data/verified-final-model.json",
    "frozen_snapshot": baseline_path.relative_to(ROOT).as_posix(),
})

generated_indexes = {"deliverable-manifest.json", "quality-assurance.json"}
local_links = 0
for document in HERE.glob("*.md"):
    for url in re.findall(r"\]\(([^)]+)\)", document.read_text()):
        if url.startswith(("https://", "http://", "#")):
            continue
        target = url.partition("#")[0]
        assert target in generated_indexes or (HERE/target).exists(), (document.name, url)
        local_links += 1

pages = read(HERE/"source-data/pdf-page-counts.json")
assert pages == {"research-report":21, "executive-summary":1,
                 "technical-specification":1, "research-progression":2}, pages
def leaves(value):
    if isinstance(value, dict):
        return sum(map(leaves, value.values()))
    if isinstance(value, list):
        return sum(map(leaves, value))
    return 1
quality = {
    "frozen_snapshot_match": True,
    "snapshot_digest_entries": leaves(actual),
    "original_official_paper_ledgers_match": True,
    "v11_protocol_sha256": sha(independent/"frozen-protocol.json"),
    "v11_financial_panel": dict(Counter(row["cohort"] for row in financial)),
    "v11_headline_values_verified": cohorts,
    "local_markdown_links_checked": local_links,
    "pdf_page_counts": pages,
    "figures": dimensions,
}
if options.test_log:
    log = options.test_log.read_text()
    result = re.search(r"Ran (\d+) tests in (\S+)s", log)
    assert result and re.search(r"^OK\s*$", log, re.M)
    quality["automated_tests"] = {"suite": "unittest discover -s tests", "passed": int(result[1]),
                                  "elapsed_seconds": float(result[2]), "exit_status": 0}
dump(HERE/"quality-assurance.json", quality)
manifest = []
for path in sorted(HERE.rglob("*")):
    if path.is_file() and path.name != "deliverable-manifest.json" and "__pycache__" not in path.parts:
        manifest.append({"path": path.relative_to(HERE).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path)})
dump(HERE/"deliverable-manifest.json", {"phase": "F3", "files": manifest})
print("Verified", len(manifest), "deliverable files and", leaves(actual), "protected digest entries")

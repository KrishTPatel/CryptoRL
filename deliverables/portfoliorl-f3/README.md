# PortfolioRL F3 deliverables

- [Research report (PDF)](research-report.pdf) · [Markdown](research-report.md)
- [One-page executive summary (PDF)](executive-summary.pdf) · [Markdown](executive-summary.md)
- [Technical specification (PDF)](technical-specification.pdf) · [Markdown](technical-specification.md) · [50-input dictionary](tables/observation-inputs.csv)
- [V1–V11 research progression (PDF)](research-progression.pdf) · [Markdown](research-progression.md)
- [Figure gallery and index](figure-index.md) · [Figure provenance JSON](figure-inventory.json)
- [Financial table exports](tables/) · [Trajectory and accounting source data](source-data/)
- [Data provenance manifest](data-provenance.json) · [Deliverable SHA-256 manifest](deliverable-manifest.json) · [Quality checks](quality-assurance.json)

These documents summarize the locked research artifacts. F3 did not fit policies, re-score the reserve or change the V11 protocol. The final selection is a post-test choice.

## Rebuild locally

Run from the repository root with its existing environment. Figure generation uses Pandas and Matplotlib. PDF composition uses Python Markdown, Playwright and a local Chrome/Chromium executable. The audited build uses the macOS Chrome executable when present; set `PORTFOLIORL_CHROME` to a different executable if needed.

```bash
.venv/bin/python deliverables/portfoliorl-f3/scripts/audit.py
.venv/bin/python deliverables/portfoliorl-f3/scripts/specification.py
.venv/bin/python deliverables/portfoliorl-f3/scripts/figures.py
.venv/bin/python deliverables/portfoliorl-f3/scripts/build_report.py
.venv/bin/python deliverables/portfoliorl-f3/scripts/print_pdfs.py
.venv/bin/python deliverables/portfoliorl-f3/scripts/verify.py
```

The package's scripts read preserved checkpoints, experiment records and archived replay results. They require no network data. Workload scope and exclusions are in Appendix A. The four HTML files are printable document intermediates.

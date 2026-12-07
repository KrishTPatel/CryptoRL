# Repository migration

PortfolioRL is the active application. Archive contents were moved in place on December 5, 2026. The December 7 cleanup removed root-level PPO entry points and other legacy source aliases. The exact feature source bytes authenticated by the frozen ETF protocol now live at `cryptorl/etf/frozen/feature_processor.py.snapshot`. The runnable feature processor and its dependencies live in `old_versions/bitcoin/shared/`. Dependency lists live in `requirements/`. The model and run paths referenced by saved configurations and frozen manifests still resolve through their original compatibility links.

| Path | Purpose |
| --- | --- |
| `portfoliorl/` | ETF scheduler, market monitoring, benchmark publishing, and read-only attribution |
| `cryptorl/etf/` | ETF data ingestion, frozen-compatible features and Gymnasium environment, PPO evaluation, paper accounting |
| `dashboard/` | Default ETF terminal, shared financial charts, replay, and Bitcoin archive entry point |
| `old_versions/bitcoin/V1…V7/` | Versioned training/evaluation code and original research artifacts |
| `old_versions/bitcoin/shared/` | Historical processing, environments, helper code, and research history |
| `old_versions/bitcoin/phase11/` | Archived frozen implementation, manifests, normalizer, checkpoints and research output |
| `data/` | Original Bitcoin data mount with the reserved market files untouched |
| `runs/etf/` | Pinned ETF inputs, checkpoint cohorts, frozen protocol, replays and independent paper ledgers |
| `runs/paper_trading/` | Existing Bitcoin paper session database and logs, left at their original paths |
| `models/` | Legacy checkpoint paths preserved as relative compatibility links |
| `scripts/`, `tests/`, `docs/` | Launchers, verification, and reports |

The [machine-readable migration manifest](repository_migration.json) lists 7,439 individual file moves with SHA-256 hashes. For historical commands, run the versioned modules from the repository root as shown in the [Bitcoin archive guide](../old_versions/bitcoin/README.md). The manifest records the original December 5 migration. Large local artifacts remain ignored by Git and are stored once. Back up the ignored artifact directories separately when checking out the project elsewhere.

ETF data and trained artifacts stayed at their sealed `runs/etf/` paths. The original ledger was kept as `paper.json`, with the two newly enabled frozen models in `paper_accounts/`. The migration verified 136 protected ETF files before and after, including all selected checkpoints, the sealed normalizer, final results, and replay files. The reserved Bitcoin dataset was neither opened nor hashed. No frozen protocol was rewritten.

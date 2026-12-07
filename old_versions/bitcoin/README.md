# Bitcoin research archive

Run commands as Python modules from the repository root using the project's environment. Use `--help` to inspect each command without launching an experiment.

| Version | Training or experiment runner | Evaluation |
| --- | --- | --- |
| [V1](V1/) | `python -m old_versions.bitcoin.V1.train_ppo` or `python -m old_versions.bitcoin.V1.run_ppo_experiments` | `python -m old_versions.bitcoin.V1.evaluate_ppo` |
| [V2](V2/) | `python -m old_versions.bitcoin.V2.run_ppo_v2` | `python -m old_versions.bitcoin.V2.evaluate_ppo_v2` |
| [V3](V3/) | `python -m old_versions.bitcoin.V3.run_ppo_v3` | `python -m old_versions.bitcoin.V3.evaluate_ppo_v3` |
| [V4](V4/) | `python -m old_versions.bitcoin.V4.run_ppo_v4` | `python -m old_versions.bitcoin.V4.evaluate_ppo_v4` |
| [V5](V5/) | `python -m old_versions.bitcoin.V5.run_ppo_v5` | `python -m old_versions.bitcoin.V5.evaluate_ppo_v5` |
| [V6](V6/) | `python -m old_versions.bitcoin.V6.run_ppo_v6` | `python -m old_versions.bitcoin.V6.evaluate_ppo_v6` |
| [V7](V7/) | [V7 pilot and command guide](../../docs/ppo_v7.md) | [V7 evaluation methodology](../../docs/ppo_v7.md) |

The V1 experiment analyzer is `python -m old_versions.bitcoin.V1.analyze_ppo_experiments`. Common feature processing, market data and accounting live under [shared](shared/). For example, use `python -m old_versions.bitcoin.shared.trading_env` for the original price chart. The Phase 11 reporting entry point is `python -m old_versions.bitcoin.phase11.implementation.research`.

The [historical research notes](shared/RESEARCH_HISTORY.md) record the original command spellings and experiment settings. The [migration guide](../../docs/repository_migration.md) describes the compatibility paths for stored artifacts.

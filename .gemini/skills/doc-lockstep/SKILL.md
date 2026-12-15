---
name: doc-lockstep
description: Enforces single-owner documentation synchronization between code changes and README.md, docs/prd_early_retirement_calc.md, and docs/design_doc_early_retirement.md in the Early Retirement Simulator for Zurich and Austria (fi). Use whenever adding or modifying simulation logic, data sources, SimConfig parameters, tax rules, or Streamlit UI controls.
---

# Documentation Lockstep Skill (`doc-lockstep`)

## When to Use
Follow this checklist before finishing **any** task in `fi` that changes:
- `SimConfig` fields, defaults, or `__post_init__` validation rules (`src/simulation_engine.py`)
- Data sources, CSV files in `data/`, fetch scripts, or `scripts/build_historic_returns.py`
- Tax brackets, indexation rules, AHV / Pillar 2 / Pillar 3a, or Austrian tax rules (`src/tax_engine*.py`, `src/jurisdiction.py`)
- Metrics, survival/depletion/shortfall timing, outcome classification, or safe-spending search (`src/metrics.py`, `src/safe_spending.py`)
- Streamlit sidebar controls, defaults, charts, tables, or help text (`app.py`)
- Project configuration, scripts, or test layout (`pyproject.toml`, `tests/`)

## Single-Owner Matrix

Update the **canonical owner** for every changed topic; touch another document only if its high-level summary, link, or table entry changed. Avoid copying full specs across multiple files.

| Topic | Canonical Owner | Other Docs |
| :--- | :--- | :--- |
| Setup, test/lint commands, data rebuild / roll-forward, project tree | [`README.md`](../../../README.md) | — |
| Data files (`data/*.csv`), sources, gaps, attribution, Swiss-data stand-in warning | [`README.md`](../../../README.md) | PRD / DD: link only |
| Sidebar inputs (defaults & bounds), tax/pension/spending rules & statutes, output/KPI definitions, Austria design decisions | [`docs/prd_early_retirement_calc.md`](../../../docs/prd_early_retirement_calc.md) | README: 1-line summary; DD: link |
| Architecture, `SimConfig` dataclass & validation table, monthly tick order, `Jurisdiction` protocol, return-generator formulas & build checks, UI state/caching mechanics, test map | [`docs/design_doc_early_retirement.md`](../../../docs/design_doc_early_retirement.md) | PRD / README: link |

## Additional Code Surfaces to Keep Consistent
- **UI help text (`app.py`)**: sidebar widget `help` strings, warning banners, and metric/chart tooltips.
- **Generated header template (`scripts/build_historic_returns.py`)**: re-run the build script (CHF and `--currency EUR`) whenever data sources or build behavior change so `src/historic_returns*.py` stay in sync (`test_generated_historic_returns_in_sync`).

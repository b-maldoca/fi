# Repository Rules & Conventions (`fi`)

## 1. Documentation Lockstep Requirement (MANDATORY)
Each topic has one canonical owning document (see [`.gemini/skills/doc-lockstep/SKILL.md`](.gemini/skills/doc-lockstep/SKILL.md) for the full ownership matrix):
1. [`README.md`](README.md) — Setup, test/lint commands, jurisdiction overview, canonical data-sources table & Swiss-proxy warning, and project tree.
2. [`docs/prd_early_retirement_calc.md`](docs/prd_early_retirement_calc.md) — UI inputs (defaults & bounds), Swiss/Austrian tax/pension/spending rules with statute citations, output/KPI definitions, and Austria design decisions.
3. [`docs/design_doc_early_retirement.md`](docs/design_doc_early_retirement.md) — Architecture, `SimConfig` dataclass & validation table, monthly tick order, jurisdiction interface, return generators/pipeline, UI state/caching mechanics, and test map.

Whenever you change simulation behavior, data sources, return generators, `SimConfig`, tax calculations, or Streamlit UI inputs/outputs, update the owning document in the same turn, and update any other document only if its summary or cross-link changed. Never leave docs out of sync with code.

## 2. Quick Development Commands
- **Fast tests** (~8 s, skips Streamlit `AppTest`): `./venv/bin/pytest -m "not slow"`
- **Full tests** (~1 min, includes `tests/test_app.py`): `./venv/bin/pytest`
- **Lint** (`pyproject.toml`, Python 3.11+ syntax): `ruff check .`
- **Rebuild historic data** (offline): `./venv/bin/python scripts/build_historic_returns.py` and `--currency EUR`

## 3. Intentional Scope Decisions (Working As Intended)
- **Asset Classes**: The simulator intentionally models 5 asset sleeves (`US Stocks`, `Non-US Stocks`, `CHF/EUR Cash`, `Gold`, `Bitcoin`). Do **not** add separate Swiss equities or bond sleeves unless explicitly instructed by the user.
- **Generated Files**: `src/historic_returns.py` (CHF) and `src/historic_returns_eur.py` (EUR / Austria) are generated offline by `scripts/build_historic_returns.py` (`--currency EUR` for the latter), with raw data fetched via `scripts/fetch_source_data.py` and `scripts/fetch_source_data_at.py`. Never hand-edit either generated file; modify `scripts/build_historic_returns.py` and re-run it.

---
name: doc-lockstep
description: Enforces strict lockstep synchronization between code changes and README.md, docs/prd_early_retirement_calc.md, and docs/design_doc_early_retirement.md in the Early Retirement Simulator for Zurich and Austria (fi). Use whenever adding or modifying simulation logic, data sources, SimConfig parameters, tax rules, or Streamlit UI controls.
---

# Documentation Lockstep Skill (`doc-lockstep`)

## When to Use
Invoke and follow this checklist before finishing **any** task in the `fi` repository that changes:
- `SimConfig` fields, defaults, or `__post_init__` validation rules (`src/simulation_engine.py`)
- Data sources, CSV files in `data/`, `scripts/fetch_source_data.py`, `scripts/fetch_source_data_at.py`, or `scripts/build_historic_returns.py` (`src/historic_returns.py`, `src/historic_returns_eur.py`)
- Tax brackets, indexation rules, AHV / Pillar 2 / Pillar 3a logic, or Austrian tax rules and country defaults (`src/tax_engine.py`, `src/tax_engine_at.py`, `src/jurisdiction.py`, `src/simulation_engine.py`)
- Post-processing metrics, survival/shortfall/depletion timing, outcome classification, or the highest-safe-spending search (`src/metrics.py`, `src/safe_spending.py`)
- Streamlit sidebar controls, defaults, charts, or summary tables (`app.py`)

## Lockstep Synchronization Checklist

1. **[`README.md`](../../../README.md)**:
   - Update **Jurisdictions & Implementation Status** if anything country-specific changed.
   - Update **Features** if user-facing behavior, asset sleeves, or tax/spending strategies changed.
   - Update **Data Sources & Provenance** if any dataset in `data/` or generator logic in `scripts/` changed.
   - Update **Project Structure** if files or scripts were added, renamed, or removed.

2. **[`docs/prd_early_retirement_calc.md`](../../../docs/prd_early_retirement_calc.md)**:
   - Update **§3 Scope & Phasing** if high-level capabilities changed.
   - Update **§4.1 Data Inputs** for any new/modified sidebar sliders, number inputs, selectboxes, or defaults.
   - Update **§4.2 Emulation Engine & Calculation Logic** for any changes to tax formulas, pension rules, or return/inflation generators.
   - Update **§4.3 Outputs & Visualizations** if metrics, charts, or tables changed.
   - Update **§8 Austria Jurisdiction (Country Switch)** for any Austria-specific input, rule, or output.

3. **[`docs/design_doc_early_retirement.md`](../../../docs/design_doc_early_retirement.md)**:
   - Update **§3.1 User State & Configuration** validation rules and parameter descriptions.
   - Update **§3.2 Tax & Pension Engine** and **§3.3 Simulation Engine (The Core Loop)** (monthly tick execution order) if core math changed.
   - Update **§3.4 Return Generators & Data Provenance** if `scripts/build_historic_returns.py` or `data/` changed, and **§3.5 Highest Safe Spending** if `src/safe_spending.py` changed.
   - Update **§4 Data Models** (`@dataclass class SimConfig`) so the code block in the Design Doc matches `src/simulation_engine.py` field-for-field.
   - Update **§5 UI Layout (Streamlit)** so the sidebar section count and widget list match `app.py`.
   - Update **§7 Multi-Jurisdiction Design (Austria)** for any change to `src/jurisdiction.py`, `src/tax_engine_at.py`, the EUR return data, or the Austria-mode UI.

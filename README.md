# Early Retirement Simulator (Zurich · Austria)

A local Python + Streamlit financial simulator for post-retirement (FIRE) decumulation planning in **Canton Zurich, Switzerland** and **Austria** (selectable via the **Country** control in the sidebar). It models a single individual with no dependents over a configurable multi-decade retirement horizon.

* **Requirements, inputs & tax rules**: [`docs/prd_early_retirement_calc.md`](docs/prd_early_retirement_calc.md)
* **Technical design, `SimConfig` & engine internals**: [`docs/design_doc_early_retirement.md`](docs/design_doc_early_retirement.md)

## Getting Started

### Prerequisites & Installation

* Python **3.11+** and `venv`. (`requirements.txt` specifies lower bounds only; tested on Python 3.11+ / Streamlit 1.58.)

```bash
git clone git@github.com:b-maldoca/fi.git
cd fi
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Running the App

```bash
./venv/bin/streamlit run app.py
```

Opens locally at `http://localhost:8501`. All computation runs on your machine; no financial data leaves your computer.

### Running Tests & Linting

* **Fast unit & integration suite** (~8 s; skips Streamlit `AppTest` UI tests, includes `tests/test_data_pipeline.py::test_generated_historic_returns_in_sync` which re-runs the offline build script into a temp dir):
  ```bash
  ./venv/bin/pytest -m "not slow"
  ```
* **Full suite including Streamlit UI tests** (~1 min; `tests/test_app.py` is marked `slow`):
  ```bash
  ./venv/bin/pytest
  ```
* **Single test file**:
  ```bash
  ./venv/bin/pytest tests/test_tax_engine.py
  ```
* **Linting** (`pyproject.toml` configures Ruff for Python 3.11+; `ruff` is an optional dev tool not bundled in `requirements.txt`):
  ```bash
  ruff check .
  ```

## Jurisdictions (Switzerland vs. Austria)

Both jurisdictions run in the same app and engine (`SimConfig(country="CH" | "AT", ...)`). Full statutory rules and design decisions live in [PRD §4.2](docs/prd_early_retirement_calc.md#42-calculation-logic-switzerland) and [PRD §6](docs/prd_early_retirement_calc.md#6-austria-jurisdiction-country-switch).

| Area | Switzerland (Canton Zurich) | Austria |
| :--- | :--- | :--- |
| Currency & default start wealth | CHF (`2,450k` liquid + `450k` P2 + `5 × 20k` P3a) | EUR (`3,000k` liquid; no locked pillars) |
| Income tax | Federal + Zurich 2026 tariffs (95% / 119% Steuerfuss), 11.5% federal cap | § 33 EStG 2026 tariff, § 67 13th/14th bands (€2,615 Freigrenze), pensioner credit |
| Wealth tax | Zurich progressive tariff on year-end liquid wealth | None |
| Capital gains tax | None (average-cost basis still tracked) | 27.5% KESt on stocks, gold ETC & Bitcoin, in-year loss offset, Regelbesteuerungsoption |
| Dividends & interest | Progressive income tax; 15% US dividend withholding + DA-1 credit (or lost in IE ETF) | 27.5% KESt (dividends distributed to cash first) / 25% on bank interest; US withholding assumed fully credited |
| Pre-65 mandatory contributions | AHV non-worker (`568.05–28,402.50 CHF/yr`, 2027 `AS 2026 541` incl. 5% SVA ZH fee, deductible; continues to 65 even on early AHV) | § 16 ASVG health self-insurance (editable, `€565.25/mo` 2026, CPI + `0.7%/yr` real wage growth; for life if pension = 0) |
| State pension | Monthly AHV from age `63–70` (default `65`, statutory early/deferral factors), paid `13×/yr` incl. 13th AHV | Monthly gross ASVG pension from age `65`, paid `14×/yr` (6% health contrib capped at €6,930/payment) |
| Locked pensions | Pillar 2 (age 65) & up to 5 Pillar 3a accounts (ages 60–64); separate capital withdrawal tax | Out of scope (rejected if > 0) |
| Tax bracket indexation | Default `100%` of CPI; high-water mark (never lowered in deflation) | Default `66.7%` of CPI (§ 33a EStG); deflation years skipped |
| Ending NW & success metric | Gross (liquid wealth carries no latent tax) | Gross of latent KESt by design (~18% of median ending NW at defaults; deducted only in the after-tax watermark) |
| Tax verification | Golden tests vs. official 2026 ESTV calculator (within CHF 1–4) | Golden tests vs. 2026 BMF Brutto-Netto-Rechner for pensions (13 cases, ≤ €0.13) + hand-computed KESt examples |

## Features

* **Three Side-by-Side Simulation Engines**: **Historic Backtesting** (1922–2025 contiguous cohorts with effective sample size $N_{\text{eff}} = T/D$, 90% Wilson CI, and Min/Max envelopes), **Politis–Romano Stationary Bootstrap** (geometric blocks, default mean `5` years, circular wrap-around), and **Parametric Monte Carlo** (Ito-corrected lognormal with cross-asset correlations, defaults calibrated to the selected home-currency history and PPP assumption).
* **Currency / PPP Adjustment & Bitcoin Copula**: Rescales foreign-priced sleeves (`US Stocks`, `Non-US Stocks`, `Gold`) across all three engines from raw historic real FX drift (`+0.70%/yr` CHF, `+0.57%/yr` EUR) to Relative PPP neutrality (`0.00%/yr` default). Synthetic Bitcoin (`7%` mean, `50%` vol default) couples monthly log-returns to full-sample standardized US equity shocks (default $\rho = 0.50$).
* **Rebalancing, Pfau Cash Tent & Smart Cash Buffer**: Supports **Cash Tent** (linear rising-equity glidepath sized from expenses + estimated Year-0 taxes), Monthly, Quarterly, Yearly, Threshold, and Never rebalancing, plus an optional **Smart Cash Buffer** that pauses rebalancing and spends cash first when after-tax net worth is below the inflation-adjusted after-tax watermark.
* **Flexible Spending, Fees & AHV Timing**: **Static**, **Dynamic (Floor & Ceiling)**, and **Vanguard Dynamic** (with tax-inclusive UI Target Withdrawal Rate bi-directionally synchronized with Annual Base Expenses), ongoing **Annual Portfolio Fee / TER** drag across all three engines, and Swiss **AHV Claiming Age (63–70)** with statutory early/deferral adjustments and 13th AHV pension.
* **Highest Safe Spending & Tax Analytics**: Searches the highest Annual Base Expenses reaching a configurable target success rate (default `95%`) per engine; displays a Year-0 Taxes headline row (+ Day-1 Capital Withdrawal Tax when retiring at 60+), lifetime Effective Tax Rate, and a Tax Rates chart comparing Effective vs. Average Income Tax Rates.
* **Real/Nominal Toggle, Failure Timing & Year-by-Year Inspector**: Defaults all monetary charts and tables to **Real (Today's CHF/EUR)** with a 1-click toggle to Nominal; reports Depletion Rate/Age (`NW ≤ 0`), Pre-AHV Liquid Depletion, Shortfall Rate/Age, a Kaplan–Meier **Portfolio Survival by Age** chart, Top 10 Best/Worst tables ranked by outcome severity, and a full-width **Year-by-Year Path Inspector** for any concrete cohort or run.

Full functional specs and app defaults: [PRD §4](docs/prd_early_retirement_calc.md#4-functional-requirements).

## Data Sources & Provenance

All 11 normalized CSV files in `data/` are ingested by the offline builder `scripts/build_historic_returns.py` to generate `src/historic_returns.py` (CHF) and `src/historic_returns_eur.py` (EUR) over **1922–2025** (`104` years, `1,248` months). Technical construction formulas live in [Design Doc §3.3](docs/design_doc_early_retirement.md#33-return-generators--data-pipeline) and [§7.4](docs/design_doc_early_retirement.md#74-return-data-in-eur-srchistoric_returns_eurpy).

| File (`data/`) | Period (Ingested) | Source | Notes, Gaps & Attribution |
| :--- | :--- | :--- | :--- |
| `us_stocks.csv` | 1871–2025 monthly (`1922–2025`) | [wichtounet/swr-calculator](https://github.com/wichtounet/swr-calculator) | Static input. Month-end S&P 500 total-return index (USD), verified to ±0.01pp against published month-end & annual S&P 500 TR. |
| `ex_us_stocks.csv` | 1871–2025 monthly (`1970–2025` only) | [wichtounet/swr-calculator](https://github.com/wichtounet/swr-calculator) | Static input. MSCI EAFE / World ex-US TR (USD). Pre-1970 rows duplicate US stocks and are ignored. |
| `jst_exus_usd.csv` | 1900–1969 annual (`1922–1969`) | [Jordà–Schularick–Taylor Macrohistory R6](https://www.macrohistory.net/database/) | Real-GDP-weighted (`rgdpmad * pop`) ex-US equity TR across 13–15 countries/yr (excludes 4 German currency-reform rows 1923–24, 1948–49). **CC BY-NC-SA 4.0** (non-commercial, share-alike). |
| `usd_chf.csv` | 1914–2025 monthly (`1921–2025`) | SNB `devkum` (1914–1970) + FRED `DEXSZUS` month-end (1971–2025) | Public data (SNB, Federal Reserve H.10). |
| `ch_inflation.csv` | 1921–2025 monthly (`1921–2025`) | SNB `plkopr` (`D0=LD2010100`, FSO/BFS LIK) | Gap-free monthly Swiss CPI (`1921-01` to `2025-12`). Public data (SNB / FSO). |
| `gold_usd.csv` | 1871–2025 monthly (`1921–2025`) | Legacy swr-calculator pre-1968 + [LBMA](https://prices.lbma.org.uk) London PM fix month-end (Apr 1968+) | Pre-1968 leg (retained in-place) is smoothed annually; Apr 1968+ carries real monthly CHF returns. |
| `ch_cash_rate.csv` | 1900–2025 annual (`1922–2025`) | JST R6 Swiss `bill_rate` (<1933) + SNB `zikrepro` savings deposits (`D1=S1`, 1933+) | `retail_rate` drives simulation (`2.49%` nominal CAGR, `+0.74%` real, always ≥ 0); `wholesale_rate` kept for reference only. JST leg **CC BY-NC-SA 4.0**. |
| `us_cpi.csv` | 1871–2025 monthly (`1921–2025` Dec) | Legacy swr-calculator (<1913) + FRED `CPIAUCNS` (1913+) | **Build-time PPP derivation only** (never loaded at runtime). Oct 2025 is missing in FRED; only Dec observations are used. Pre-1913 leg retained in-place. |
| `usd_eur.csv` | 1957–2025 monthly (`1957–2025`) | BIS `WS_XRU` `M.AT.EUR.E` (ATS at 13.7603 pre-1999) | Austria / EUR build. Matches ECB daily month-ends 1999+ identically. Pre-1958 uses PPP-implied rate (see warning below). |
| `at_inflation.csv` | 1948–2025 monthly (`1957–2025`) | BIS `WS_LONG_CPI` (<Dec 1959) + Statistik Austria OGD VPI 1958 (Dec 1959+) | Austria / EUR build. Pre-1958 uses Swiss CPI (see warning below). |
| `at_cash_rate.csv` | 2000–2025 annual (`2000–2025`) | ECB `MIR` Austrian household deposits ≤ 1 yr | Austria / EUR build. Pre-2000 uses Swiss savings rate (see warning below). |

**Monthly vs. annual cadence** (1922–2025 real CAGRs — CHF / EUR): US stocks (`7.0%` / `7.1%`, real monthly all years), Ex-US stocks (`5.7%` / `5.8%`, real monthly 1970+, annual smoothed 1922–1969), Gold (`1.6%` / `1.8%`, real monthly Apr 1968+, annual smoothed before), Cash (`0.7%` / `0.6%`, annual smoothed all years), Bitcoin (synthetic Gaussian-copula lognormal throughout).

> [!WARNING]
> **Austrian history before 1958 is Swiss data, and Austrian cash returns before 2000 are derived from Swiss data.** Austria has no usable inflation or cash-rate series for 1922–1957 (1921–22 hyperinflation, 1938 annexation, 1945–47 currency reforms). For those 36 years `src/historic_returns_eur.py` uses Swiss CPI (`data/ch_inflation.csv`) as Austrian inflation, the Swiss retail savings rate (`data/ch_cash_rate.csv`) as EUR Cash, and a PPP-implied rather than market EUR/USD rate for equities and gold. For **1958–1999**, EUR Cash is the Swiss savings rate translated to EUR under relative PPP (Swiss real return + Austrian CPI). Real Austrian data starts in 1958 (FX and CPI) and 2000 (cash). Both segments are flagged in `src/historic_returns_eur.py` (`HISTORIC_YEAR_IS_SWISS_PROXY`, `HISTORIC_YEAR_CASH_IS_SWISS_PROXY`) and disclosed in the UI.

### Rebuilding & Rolling Data Forward

```bash
./venv/bin/python scripts/fetch_source_data.py                     # network -> CH / shared CSVs in data/
./venv/bin/python scripts/build_historic_returns.py                # offline -> src/historic_returns.py (CHF)
./venv/bin/python scripts/fetch_source_data_at.py                  # network -> AT / EUR CSVs in data/
./venv/bin/python scripts/build_historic_returns.py --currency EUR # offline -> src/historic_returns_eur.py
```

* Fetch scripts cache raw downloads in `.cache/` (gitignored) and overwrite fetched CSVs in `data/` in place; pass `--refresh` to re-download.
* Monthly CSVs use headerless `month,year,value` rows.
* **Annual roll-forward**: bump `LAST_YEAR` in `scripts/_fetch_common.py`, extend the `wholesale_rate` reference list in `scripts/fetch_source_data.py`, and manually append new rows to the static inputs (`data/us_stocks.csv` and `data/ex_us_stocks.csv` — plus note that the pre-1968 gold and pre-1913 US CPI legs exist only inside `data/gold_usd.csv` and `data/us_cpi.csv` and are preserved by in-place splicing).
* **Licensing**: this repository carries no `LICENSE` file. Bundled third-party datasets remain subject to their upstream terms (notably JST Macrohistory R6 under **CC BY-NC-SA 4.0**).

## Project Structure

```text
├── app.py                              # Streamlit frontend UI (country switch: Switzerland / Austria)
├── data/                               # Normalised source datasets (all 11 files ingested)
│                                       #   us_stocks.csv      month-end S&P 500 TR, USD, monthly (1871–2025)
│                                       #   ex_us_stocks.csv   ex-US equities, USD, monthly (1871–2025; 1970+ ingested)
│                                       #   jst_exus_usd.csv   JST real-GDP-weighted ex-US, USD, annual (1900–1969)
│                                       #   usd_chf.csv        month-end USD/CHF (SNB pre-1971, FRED after)
│                                       #   ch_inflation.csv   Swiss CPI, monthly (SNB plkopr, gap-free 1921–2025)
│                                       #   gold_usd.csv       LBMA PM fix, USD, monthly (Apr 1968+ real)
│                                       #   ch_cash_rate.csv   CHF retail savings rate (JST <1933, SNB 1933+) + wholesale ref
│                                       #   us_cpi.csv         US CPI-U, monthly, FRED from 1913 (build-time PPP only)
│                                       #   usd_eur.csv        month-end EUR per USD, BIS (1957+)               [Austria]
│                                       #   at_inflation.csv   Austrian CPI, Statistik Austria VPI 1958 + BIS   [Austria]
│                                       #   at_cash_rate.csv   Austrian household deposit rates, ECB MIR (2000+) [Austria]
├── src/                                # Importable `src` package
│   ├── __init__.py                     # Re-exports core public entrypoints (`SimConfig`, `run_simulation`, ...)
│   ├── simulation_engine.py            # Monthly decumulation loop, cost-basis tracking, Monte Carlo generators
│   ├── jurisdiction.py                 # Country dispatch: `COUNTRY_DEFAULTS`, `Jurisdiction`, `Switzerland`, `Austria`
│   ├── tax_engine.py                   # Swiss Federal & Canton Zurich 2026 tax and AHV calculations
│   ├── tax_engine_at.py                # Austrian 2026 tariff, KESt, Regelbesteuerungsoption, pension & health rules
│   ├── metrics.py                      # Pure post-processing metrics (success, survival, timing, severity, tax rates)
│   ├── safe_spending.py                # Highest safe spending search
│   ├── historic_returns_common.py      # Shared `HistoricDataset` runtime (PPP scaling, BTC copula, bootstrap, Wilson CI)
│   ├── historic_returns.py             # GENERATED: CHF historic arrays + thin wrappers
│   └── historic_returns_eur.py         # GENERATED: EUR / Austria counterpart with Swiss-proxy flags
├── scripts/
│   ├── _fetch_common.py                # Shared fetch/cache, SNB CSV parser, `LAST_YEAR`, monthly CSV writer
│   ├── fetch_source_data.py            # Network: FRED, SNB, LBMA, JST -> CH / shared CSVs in `data/`
│   ├── fetch_source_data_at.py         # Network: BIS, ECB, Statistik Austria -> AT / EUR CSVs in `data/`
│   └── build_historic_returns.py       # Offline: `data/` -> `src/historic_returns.py` (`--currency EUR` -> `_eur.py`)
├── tests/
│   ├── helpers.py                      # Shared `make_config` helper
│   ├── test_sim_config.py              # `SimConfig` defaults, validation, and matrix shape checks
│   ├── test_monte_carlo.py             # Monte Carlo returns, correlations, inflation, lognormal calibration
│   ├── test_historic_returns.py        # Historic CHF matrices, stationary bootstrap, PPP scaling, BTC copula
│   ├── test_historic_returns_eur.py    # EUR series and Swiss-data stand-in segments
│   ├── test_data_pipeline.py           # CSV sanity, provenance pins, package exports, build sync, cohort alignment
│   ├── test_pensions.py                # Swiss Pillar 2/3a liquidations, AHV, watermark, cash interest tax
│   ├── test_cash_tent.py               # Cash Tent glidepath target weights and Year-0 tax estimation
│   ├── test_rebalancing.py             # Monthly/Quarterly/Threshold rebalancing, Smart Cash Buffer, bankruptcy
│   ├── test_spending.py                # Dynamic Floor & Ceiling and Vanguard Dynamic spending strategies
│   ├── test_bracket_indexation.py      # Inflation-indexed Swiss tax brackets and AHV step scaling
│   ├── test_tax_engine.py              # Swiss tax unit tests + ESTV 2026 golden tests
│   ├── test_tax_engine_at.py           # Austrian tax rules: BMF 2026 golden tests + statutory examples
│   ├── test_jurisdiction.py            # Country registry/dispatch, deflation indexation, Swiss DA-1 credit
│   ├── test_austria_engine.py          # Austria inside `run_simulation` (KESt, outflow solver, health, pension)
│   ├── test_cost_basis.py              # Average-cost basis helpers and gain tracking
│   ├── test_metrics.py                 # Unit tests for `src/metrics.py`
│   ├── test_safe_spending.py           # Highest safe spending search and lifetime effective tax rate
│   └── test_app.py                     # Streamlit `AppTest` UI smoke tests (`@pytest.mark.slow`)
├── docs/
│   ├── prd_early_retirement_calc.md    # Product Requirement Document (inputs, rules, outputs)
│   └── design_doc_early_retirement.md  # Technical Design Document (architecture, `SimConfig`, engine, UI)
├── pyproject.toml                      # Pytest (`pythonpath`, `slow` marker) and Ruff config
├── requirements.txt                    # Python dependencies
├── AGENTS.md                           # Repository rules & commands for coding agents
└── .gemini/skills/doc-lockstep/        # Agent skill: single-owner documentation sync checklist
```

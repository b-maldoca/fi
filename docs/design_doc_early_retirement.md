# Design Document: Early Retirement Simulator (Zurich · Austria)

## 1. Overview
This document specifies the technical architecture, data models, simulation loop, tax/jurisdiction interfaces, return pipeline, UI state management, and test layout of the Early Retirement Simulator covering **Switzerland (Canton Zurich)** and **Austria**. Functional inputs, statutory tax rules, and output definitions live in [`prd_early_retirement_calc.md`](prd_early_retirement_calc.md); dataset provenance and setup commands live in [`README.md`](../README.md).

## 2. Architecture
The application runs locally on **Python 3.11+** using **NumPy** / **Pandas** for vectorized multi-path math, **Plotly** for interactive charts, and **Streamlit** for the UI.

* **Package & import layout**: Core logic lives in `src/`, with `src/__init__.py` re-exporting 15 core entrypoints (`SimConfig`, `run_simulation`, Year-0 tax estimates, `find_highest_safe_spending`, `get_jurisdiction`, etc.) and specialized submodules imported directly. Intra-package imports are relative; `app.py` and tests import absolutely from the repo root. No `sys.path` manipulation is used: Streamlit prepends `app.py`'s directory, and `pyproject.toml` (`[tool.pytest.ini_options] pythonpath = ["."]`) configures pytest.

| Module | Responsibility |
| :--- | :--- |
| `src/simulation_engine.py` | `SimConfig`, `run_simulation`, cost-basis helpers, Cash Tent target weights, Monte Carlo return/inflation generators, `historic_lognormal_params` |
| `src/jurisdiction.py` | `COUNTRY_DEFAULTS`, `Jurisdiction` protocol, `_BaseJurisdiction`, `Switzerland`, `Austria`, `get_jurisdiction`, `indexed_tax`, `year_0_tax_assessment` |
| `src/tax_engine.py` | Stateless vectorized Swiss Federal & Canton Zurich 2026 tariffs, 2027 AHV non-worker table (`AS 2026 541`), AHV claiming factors (`63–70`), DA-1 `calculate_foreign_tax_credit` |
| `src/tax_engine_at.py` | Stateless vectorized Austrian 2026 § 33 EStG tariff, KESt, Regelbesteuerungsoption, § 67 special payments, pensioner credit, § 16 ASVG constants |
| `src/historic_returns_common.py` | Shared `HistoricDataset` runtime: PPP scaling, Bitcoin Gaussian copula, cohort slicing, Politis–Romano stationary bootstrap, Wilson $N_{\text{eff}}$ |
| `src/historic_returns.py` | Generated CHF empirical monthly/annual arrays + thin wrappers delegating to `DATASET` |
| `src/historic_returns_eur.py` | Generated EUR / Austria counterpart with Swiss-proxy flags (`SWISS_PROXY_LAST_YEAR`, `HISTORIC_YEAR_IS_SWISS_PROXY`, etc.) |
| `src/metrics.py` | Pure post-processing: inflation deflators, success mask, survival curves, depletion/shortfall timing, outcome severity & `worst_path_order`, TL;DR classification, `funded_outflows`, withdrawal & tax rates, `representative_path_indices`, `path_year_statement` |
| `src/safe_spending.py` | Highest-safe-spending exponential bracket + bisection search (`find_highest_safe_spending`, `SafeSpendingResult`) |
| `app.py` | Streamlit UI, Session State & callback sync, `@st.cache_data` execution pipelines, Plotly chart rendering |

## 3. Core Modules

The engine is organized into four core modules (with `SimConfig` and output schemas in §4 and Austria extensions in §7):

### 3.1. Tax & Pension Engine (`src/tax_engine.py`)
Stateless vectorized Swiss tax calculations invoked only through `Switzerland` in `src/jurisdiction.py` (§7.2). All public functions preserve input shape and return type (`_is_scalar` / `_as_output`: scalar in → `float` out, array in → `ndarray` out) and clamp negative inputs to `0`.

* **Compiled brackets (`_calculate_bracket_tax`)**: `@lru_cache` helper `_compiled_brackets` precomputes cumulative bracket taxes once per tariff table and evaluates vectorized arrays via `np.interp` plus a top-rate tail.
* **2026/2027 Base Tables & Multipliers**: `FEDERAL_INCOME_BRACKETS` (2026 Art. 36 Abs. 1 DBG), `ZURICH_INCOME_BRACKETS` (2026 § 35 Abs. 1 StG ZH), `ZURICH_WEALTH_BRACKETS` (2026 § 47 Abs. 1 StG ZH), the **2027** AHV non-worker table (`AS 2026 541`, Art. 28 Abs. 1 AHVV: `541–27,050 CHF` base across `360k` / `1.76M` / `9.16M` thresholds × `1 + AHV_ADMIN_FEE_RATE` with `AHV_ADMIN_FEE_RATE = 0.05` → `568.05–28,402.50 CHF`), and `ahv_claiming_factor(claiming_age)` (`AHV_CLAIMING_FACTORS`, ages `63–70`: `0.864..1.315`). Shared 2026 Zurich City defaults: `ZURICH_CANTONAL_MULTIPLIER = 0.95`, `ZURICH_CITY_MUNICIPAL_MULTIPLIER = 1.19`. Golden-tested against the official ESTV 2026 calculator (`tests/test_tax_engine.py::test_*_matches_estv_2026`).
* **Income Tax (`calculate_income_tax`)**: `_federal_income_tariff(x)` applies the federal brackets capped at `0.115 * x` (Art. 128 BV), plus Zurich base brackets × `(cantonal_multiplier + municipal_multiplier)`.
* **Capital Withdrawal Tax (`calculate_capital_withdrawal_tax`)**: `_federal_income_tariff(C) / 5.0` (Art. 38 DBG) + `max(0.02 * C, 20.0 * T_ZH(C / 20.0)) * (cantonal_multiplier + municipal_multiplier)` (§ 37 StG ZH). Positively homogeneous of degree 1 in bracket edges.
* **US Withholding & DA-1 (`calculate_foreign_tax_credit`)**: In `Switzerland.assess_annual_taxes`, `W = us_dividend_withholding_rate * us_dividends`. When `us_withholding_credit and W >= FOREIGN_TAX_CREDIT_MIN_CLAIM (100.0)`, dividends are declared gross and `credit = min(W, min(us_dividends, taxable_income) * gross_income_tax / taxable_income)` reduces `income_tax` (stored in `tax_details["foreign_tax_credit"]`); otherwise dividends are declared net (`dividends - W`) with zero credit. `us_withholding_tax` is included in `tax_components` whenever the rate is positive.
* **Bracket Indexation (`indexed_tax` in `src/jurisdiction.py`)**: Evaluates `f * fn(x / f)` rather than maintaining inflated table copies. Exact for piecewise-linear tariffs and the AHV step function (with relative float64 ULP tolerance `1e-12` at step boundaries). Rates and multipliers are never indexed.

### 3.2. Simulation Engine (`src/simulation_engine.py`)
`run_simulation(config, return_matrix, inflation_matrix=None)` resolves `jurisdiction = get_jurisdiction(config.country)` once, validates `return_matrix.shape == (num_runs, duration_years * 12, 5)` and optional `inflation_matrix.shape == (num_runs, duration_years)`, precomputes `target_weights_by_year = [get_target_weights(config, y) for y in range(duration_years)]` once per year, initializes `cost_basis = liquid_assets.copy()` (§7.3), and executes `m in range(duration_years * 12)` across 5 sleeves (`0: US Stocks`, `1: Non-US Stocks`, `2: Cash`, `3: Gold`, `4: Bitcoin`):

1. **Start-of-Year Pension Liquidations (`m % 12 == 0`)**: Delegates to `jurisdiction.liquidate_pensions` using start-of-year `bracket_factors` (so Year-0 Day-1 payouts use unindexed `f = 1.0`). Net proceeds clear negative cash debt first before `_buy` invests surplus proportionally to `current_target_weights`.
2. **Annual Inflation & Bracket Update (`m % 12 == 0`)**: Uses `inflation_matrix[:, year]` (or generates it up front via `generate_monte_carlo_inflation(..., seed=config.seed)` when `None`). Updates `inflation_factors *= np.maximum(0.01, 1.0 + inflation)`, `indexed_cpi_level *= np.maximum(0.01, 1.0 + config.bracket_indexation * inflation)`, and `bracket_factors = jurisdiction.next_bracket_factors(...)` (CH: high-water mark; AT: skips negative inflation).
3. **Market Returns, Fee Drag & Bankruptcy (Every Month)**: Locked Pillar 2/3a grow by target US/Non-US equity weights (50/50 fallback if target equity weight = 0, floored at `-100%`). Negative total liquid wealth consolidates debt into Cash (booking non-cash liquidation and zeroing non-cash basis). Positive balances earn `return_matrix[:, m, :]` (floored at `0`); negative balances accrue a 5% APY penalty (`1.05**(1/12) - 1`). When `annual_fee_rate > 0`, applies `monthly_fee_factor = (1 - annual_fee_rate)**(1/12)` to positive non-cash sleeves (`NON_CASH_ASSETS`) and locked Pillar 2/3a (Cash exempt; `cost_basis` unchanged), accumulating annual deductions into `fees_paid`.
4. **Monthly State Pension (`current_age >= pension_start_age`)**: Adds `effective_monthly_pension * (payments_per_year / 12) * inflation_factors` to Cash (`13/12` CH from `ahv_claiming_age`, `14/12` AT from `65`) and syncs cash cost basis.
5. **Intra-Year Rebalancing (`m % 12 < 11`)**: Evaluates `Monthly`, `Quarterly` (`m % 12 in (2, 5, 8)`), or `Threshold` (`_threshold_rebalance_mask`) for solvent runs (`total_liquid > 0`). When `enable_smart_selling` is on, evaluates `_after_tax_net_worth` lazily (only if any run triggers rebalancing) and skips runs below `initial_net_worth_after_tax * inflation_factors`.
6. **Year-End Spending, Taxes & Outflow (`m % 12 == 11`)**:
   * **Watermark & Spending (`_compute_annual_expenses`)**: Checks `is_below_watermark` using after-tax net worth (`initial_net_worth_after_tax` anchored directly to `initial_net_worth - Day-0 latent_tax`), then computes `Static`, `Dynamic (Floor & Ceiling)`, or `Vanguard Dynamic` living expenses (if `annual_base_expenses == 0` under Vanguard Dynamic, initializes `vanguard_prev_expenses = vanguard_target_rate * initial_net_worth`).
   * **Dividends, Interest & Tax Assessment**: Computes `dividends = (US + Non-US) * dividend_yield`, `us_dividends = US * dividend_yield`, and `interest = Cash * np.maximum(0.0, realized_cash_ret)` on pre-rebalance holdings. In capital-gains jurisdictions (AT), distributes dividends to cash first and solves for outflow taxes via `_solve_outflow_taxes` (§7.3).
   * **Asset Selling**: Pays `deficit = current_expenses + total_taxes` from positive liquid wealth (recording unpaid excess in `unfunded_deficit` and booking it to negative Cash). `cash_first` runs (Smart Cash Buffer downturns, and AT runs in `YEAR_END_REBALANCE_STRATEGIES`) spend positive cash first; other AT runs spend `distributed_cash` first; remainder is sold proportionally via `_sell`.
7. **Year-End Rebalancing (`m % 12 == 11`, post-outflow)**: Rebalances solvent, non-downturn runs under `YEAR_END_REBALANCE_STRATEGIES` (`Monthly`, `Quarterly`, `Yearly`, `Cash Tent`) or drifted `Threshold` toward `target_weights_by_year[year + 1]` (final year keeps its own weights), recording `carried_taxable_gains` for next year's AT assessment.

* **Cash Tent (`get_target_weights`)**: Peak Year-0 cash weight = `min(1.0, tent_duration_years * (annual_base_expenses + estimate_year_0_taxes(config)) / init_wealth)` (2-step fixed point on Year-0 Cash Tent weights), gliding linearly to `alloc_chf_cash` over `tent_duration_years` while rescaling non-cash sleeves proportionally. Bypasses to `config.base_weights()` if `tent_duration_years <= 0`, `year >= tent_duration_years`, `init_wealth <= 0`, `alloc_chf_cash >= 1.0`, or `w_peak <= alloc_chf_cash`.

### 3.3. Return Generators & Data Pipeline
Two-stage pipeline: network fetchers (`scripts/fetch_source_data.py`, `scripts/fetch_source_data_at.py`, shared `scripts/_fetch_common.py`) → normalized `data/*.csv` ([README data table](../README.md#data-sources--provenance)) → deterministic offline builder (`scripts/build_historic_returns.py`, `--currency CHF|EUR`, `--output PATH`) → `src/historic_returns.py` / `src/historic_returns_eur.py` (data arrays + thin wrappers delegating to `src/historic_returns_common.py::HistoricDataset`).

* **Index-level FX conversion & build checks**: $\text{Return}^{\text{Home}}_t = \frac{I^{\text{USD}}_t \cdot \text{FX}_t}{I^{\text{USD}}_{t-1} \cdot \text{FX}_{t-1}} - 1$. The builder asserts the gold series is gap-free across 1922–2025 and derives the real home-currency appreciation constant directly from geometric 1922–2025 drifts: $a_{\text{hist}} = \text{round}\left(1 - \frac{1 + g_{\text{FX}}}{1 + g_{\text{PPP}}}, 4\right)$ (`0.0070` CHF, `0.0057` EUR). Output has no date stamps and is pinned byte-for-byte by `tests/test_data_pipeline.py::test_generated_historic_returns_in_sync`.
* **PPP Adjustment (`HistoricDataset.apply_fx_ppp_adjustment`, `ppp_adjusted_annual_returns`)**: Scales foreign sleeves (`US`, `Non-US`, `Gold`) each month by $\text{month\_adj} = \left(\frac{1 - a_{\text{target}}}{1 - a_{\text{hist}}}\right)^{1/12}$ via $r_m^{\text{adj}} = (1 + r_m)\cdot\text{month\_adj} - 1$. The annual counterpart compounds identically and feeds `historic_lognormal_params` in `app.py` so Monte Carlo defaults share the same FX drift (annual log-volatility is invariant).
* **Bitcoin Gaussian Copula (`_generate_lognormal_monthly_returns`)**: Standardizes US monthly log-returns against the full 1922–2025 mean/std ($Z_{\text{US}, t}$), mixes with independent $\varepsilon_t \sim \mathcal{N}(0, 1)$ via $Z_{\text{BTC}, t} = \rho Z_{\text{US}, t} + \sqrt{1 - \rho^2}\,\varepsilon_t$, and applies the Ito-corrected lognormal map (`btc_mean=0.07`, `btc_vol=0.50`, `btc_equity_corr=0.50`). Historic cohort RNGs use `SeedSequence([seed, 1, i])`.
* **Historic Backtesting & Wilson $N_{\text{eff}}$**: `get_historic_return_matrix` / `get_historic_inflation_matrix` slice `total_years - duration_years + 1` contiguous cohorts; `compute_effective_sample_size` computes $N_{\text{eff}} = T / D$ and the 90% Wilson score CI ($z = 1.64485$).
* **Politis–Romano Stationary Bootstrap (`generate_bootstrapped_data`)**: Geometric block restarts ($p = 1/\text{block\_size\_years}$, default `5`) with circular wrap-around `(year_idx[:, t - 1] + 1) % total_years` jointly resampling monthly returns and annual CPI.
* **Parametric Monte Carlo (`generate_monte_carlo_returns`, `generate_monte_carlo_inflation`)**: Ito-corrected lognormal monthly returns ($\text{drift} = \ln(1 + R) - 0.5\sigma^2$) with shock correlations (`exus_equity_corr=0.75`, `gold_equity_corr` = historic home-currency annual correlation: CHF `0.08`, EUR `-0.03`, `btc_equity_corr`), constant geometric cash return $(1 + R_{\text{cash}})^{1/12} - 1$, and independent normal annual inflation seeded at `seed + 10_000`. `historic_lognormal_params(annual_returns) -> (arithmetic_mean, log_vol)` is the exact inverse used to calibrate UI defaults.

### 3.4. Highest Safe Spending (`src/safe_spending.py`)
`find_highest_safe_spending(config, return_matrix, inflation_matrix, success_pct, target_success_pct=95.0, tolerance=1_000.0) -> SafeSpendingResult` finds the highest `annual_base_expenses` (multiple of `tolerance`) with `success_rate_pct >= target_success_pct` on the same return/inflation paths (common random numbers).
* Exponentially brackets from `k_start` (`ceil(1.5 k) + 1` upward up to `k_cap = ceil(initial_net_worth / tolerance)` → `capped=True`, or `floor(k / 1.5)` downward to `0` → `reachable=False` if `0` fails), then bisects on the integer grid with memoized evaluations (~7–10 runs).
* `config_with_expenses` scales `vanguard_target_rate` proportionally for `Vanguard Dynamic` (or `expenses / start_nw` when base expenses = 0). `app.py` normalizes `config` via `_canonical_safe_spending_config` (anchoring expenses near 3% of `start_nw`) before calling `_safe_spending_cached` so editing Annual Base Expenses hits the cache.

---

## 4. Data Models

### 4.1. `SimConfig` Dataclass (`src/simulation_engine.py`)
```python
@dataclass
class SimConfig:
    num_runs: int
    duration_years: int
    inflation_mean: float
    inflation_std: float
    start_age: int
    dividend_yield: float
    spending_strategy: str = "Static" # "Static", "Dynamic (Floor & Ceiling)", "Vanguard Dynamic"
    dynamic_expense_floor_pct: float = 1.0
    dynamic_expense_ceiling_pct: float = 1.0
    vanguard_target_rate: float = 0.035
    vanguard_floor_pct: float = 0.05
    vanguard_ceiling_pct: float = 0.05
    initial_liquid_wealth: float = 0.0
    initial_pillar_2: float = 0.0
    initial_pillar_3a_accounts: list[float] = field(default_factory=list)
    alloc_us_stocks: float = 0.0
    alloc_non_us_stocks: float = 0.0
    alloc_chf_cash: float = 0.0 # Cash sleeve in both countries (CHF or EUR)
    alloc_gold: float = 0.0
    alloc_bitcoin: float = 0.0
    rebalance_strategy: str = "Yearly" # "Cash Tent", "Monthly", "Quarterly", "Yearly", "Threshold", "Never"
    rebalance_threshold: float = 0.0
    enable_smart_selling: bool = True
    annual_base_expenses: float = 0.0
    monthly_ahv_pension: float = 0.0 # Monthly gross state pension at age 65 (13x CH, 14x AT)
    ahv_claiming_age: int = STATE_PENSION_AGE # CH only: 63-70 (Art. 39-40 AHVG); ignored in AT
    annual_fee_rate: float = 0.0 # Ongoing TER/custody drag in [0, 1) on non-cash + Pillar 2/3a
    cantonal_multiplier: float = ZURICH_CANTONAL_MULTIPLIER # 0.95 (CH only)
    municipal_multiplier: float = ZURICH_CITY_MUNICIPAL_MULTIPLIER # 1.19 (CH only)
    bracket_indexation: float | None = None # None -> COUNTRY_DEFAULTS (CH 1.0, AT 2/3)
    tent_duration_years: int = 7
    real_chf_appreciation: float = 0.0 # Home-currency PPP setting passed by app.py to return module
    cash_rate: float | None = None # Year-0 cash yield; None -> COUNTRY_DEFAULTS (CH 0.01, AT 0.02)
    btc_equity_corr: float = 0.50
    seed: int = 42
    country: str = "CH" # "CH" or "AT"
    health_insurance_monthly: float = HEALTH_SELF_INSURANCE_MONTHLY # 565.25 (AT only)
    health_insurance_real_growth: float = HEALTH_SELF_INSURANCE_REAL_GROWTH # 0.007 (AT only)
    us_dividend_withholding_rate: float = US_DIVIDEND_WITHHOLDING_RATE # 0.15 (CH only)
    us_withholding_credit: bool = True # CH only: True = DA-1 credit, False = lost in fund
```

Helper properties/methods on `SimConfig`: `initial_net_worth` (`initial_liquid_wealth + initial_pillar_2 + sum(initial_pillar_3a_accounts)`) and `base_weights()` (5-element allocation vector).

### 4.2. Validation Rules (`SimConfig.__post_init__`)
| Field(s) | Rule |
| :--- | :--- |
| `country` | Checked first: must be in `COUNTRY_DEFAULTS` (`"CH"`, `"AT"`); then `None` values of `bracket_indexation` and `cash_rate` resolve to country defaults |
| `initial_pillar_3a_accounts` | `None` normalized to `[]`; all entries finite and `≥ 0` |
| `num_runs`, `duration_years`, `start_age`, `tent_duration_years`, `seed`, `ahv_claiming_age` | Strict integer (`int`/`np.integer`, rejecting `bool` and `float`); `num_runs > 0`, `duration_years > 0`, `ahv_claiming_age` in `[63, 70]`, others `≥ 0` |
| All float fields | Finite (`np.isfinite`, rejecting `NaN` and `±inf`) |
| `inflation_mean`, `cash_rate`, `health_insurance_real_growth` | `> -1.0` |
| `real_chf_appreciation` | `< 1.0` |
| `btc_equity_corr` | `[-1.0, 1.0]` |
| `dividend_yield`, `us_dividend_withholding_rate`, `annual_fee_rate` | `[0.0, 1.0)` |
| `us_withholding_credit` | `bool` (`bool` or `np.bool_`) |
| `inflation_std`, `bracket_indexation`, `rebalance_threshold`, balances, expenses, pension, multipliers, `health_insurance_monthly`, spending params | `≥ 0.0`; `vanguard_floor_pct ≤ 1.0` |
| `alloc_*` | Each `≥ 0.0`; sum `np.isclose(total, 1.0, atol=1e-4)` |
| `spending_strategy`, `rebalance_strategy` | Must be in `VALID_SPENDING_STRATEGIES` / `VALID_REBALANCE_STRATEGIES`; for `Dynamic (Floor & Ceiling)`, `dynamic_expense_floor_pct ≤ dynamic_expense_ceiling_pct` |
| Austria-only guard | When `country == "AT"`, `initial_pillar_2` and all `initial_pillar_3a_accounts` must be `0.0` |

### 4.3. Simulation Output Dictionary
| Key | Shape / Type | Description |
| :--- | :--- | :--- |
| `net_worth`, `liquid_assets`, `pillar_2`, `pillar_3a` | `(years, runs)` | Year-end balances |
| `liquid_assets_by_class`, `cost_basis_by_class` | `(years, runs, 5)` | Year-end balances & average-cost basis per sleeve (cash always at cost) |
| `taxes_paid`, `expenses_paid` | `(years, runs)` | Annual taxes and living expenses **due** (for depleted runs, use `metrics.funded_outflows` to subtract `unfunded_deficit`) |
| `fees_paid` | `(years, runs)` | Annual portfolio fee drag (TER / custody) deducted internally from non-cash sleeves and locked pensions |
| `unfunded_deficit` | `(years, runs)` | Unpaid portion of `expenses + taxes` beyond positive liquid wealth (booked to negative Cash) |
| `income_dividends`, `income_interest`, `income_ahv` | `(years, runs)` | Annual dividends, taxable cash interest, and gross state pension (13× CH adjusted for `ahv_claiming_age`, 14× AT) |
| `below_watermark` | `(years, runs)` bool | Whether after-tax NW was below the inflation-adjusted after-tax starting watermark at Month 11 |
| `realized_gains`, `unrealized_gains` | `(years, runs)` | Non-cash annual realized gains (incl. EOY rebalance) and year-end `value − basis` |
| `tax_components` | `dict[str, (years, runs)]` | Annual breakdown summing to `taxes_paid` minus CH capital withdrawal tax (CH: `income_tax`, `wealth_tax`, `ahv_contributions`, optional `us_withholding_tax`; AT: `income_tax`, `kest`, `health_insurance`) |
| `tax_details` | `dict[str, (years, runs)]` | Non-additive info (CH: `foreign_tax_credit`, `taxable_income`; AT: `taxable_income`) |
| `initial_net_worth`, `initial_net_worth_after_tax` | `float` | Gross starting NW (success criterion) and after-tax starting NW (watermark) |

---

## 5. UI Architecture & State Management (`app.py`)
User-facing inputs and output definitions are owned by [PRD §4.1](prd_early_retirement_calc.md#41-data-inputs) and [§4.3](prd_early_retirement_calc.md#43-outputs--visualizations). Implementation mechanics in `app.py`:

* **Sidebar Order & Allocation Guard**: Renders the **Country** selector followed by 11 sections (**Currency / PPP Assumption** is rendered *before* **Monte Carlo Parameters** so the PPP slider calibrates MC defaults). All sidebar widgets render before the `if not alloc_valid: st.stop()` guard so intermediate two-step allocation edits never discard downstream widget state.
* **Vanguard TWR Sync (`on_expenses_change` / `on_twr_change`)**: Fixed-point iteration solves `E_0 + Taxes_0(E_0) = TWR × NW_0` using live sidebar inputs (`_vanguard_sync_sig`). Both callbacks check `_live_alloc_valid()` and the TWR widget is disabled while allocation is invalid. Converts to net `vanguard_target_rate = annual_expenses / total_start_nw` for `SimConfig`.
* **MC Mean Override Tracking (`_on_mc_mean_change`)**: Tracks per-sleeve `_user_edited_mc_ret_*` flags so manually edited US/Non-US/Gold means survive PPP slider moves while unedited sleeves stay coupled to the slider (returning an input to the current calibrated default re-attaches it).
* **Caching**: `@st.cache_data(show_spinner=False, max_entries=32)` wraps `_run_cached(method, config, *args)` (pruning 4 UI-unused keys from the returned history dict) and `_safe_spending_cached(method, config, success_pct, target_success_pct, *args)` (normalizing `config` via `_canonical_safe_spending_config`). Editing `success_pct` or single-engine inputs never recomputes unaffected engines.
* **Rendering Helpers, Display Currency Toggle & Year Inspector**: A top-of-page **Display Currency** radio (`display_currency_mode`: `Real (Today's money)` default vs. `Nominal (Future money)`) scales all monetary charts and the Year-by-Year Inspector without invalidating simulation caches. `render_year_0_taxes` renders the 3–5 headline metrics above the engine columns (`AppTest` locates the Historic Backtesting column as the first column holding a `plotly_chart`). `render_results` delegates to `_render_kpis`, `_render_wealth_and_survival_charts`, `_render_cashflow_and_tax_charts`, and `_render_cohort_tables` using shared `_apply_chart_layout` and `_add_pension_vlines`. Below the 3 columns, `render_year_inspector` builds a single-path annual statement via `metrics.representative_path_indices` and `metrics.path_year_statement`. Every `st.plotly_chart` and `st.dataframe` passes a unique `key=f"{title}_..."` so identical charts across columns never collide.

---

## 6. Testing

Configured in `pyproject.toml` (`pythonpath = ["."]`, `testpaths = ["tests"]`, `slow` marker registered). Fast suite (`pytest -m "not slow"`) runs in ~8 s; full suite including `tests/test_app.py` (`pytestmark = pytest.mark.slow`) runs in ~1 min.

| Test File(s) | Coverage |
| :--- | :--- |
| `tests/helpers.py` | Shared `make_config(**overrides)` helper |
| `tests/test_sim_config.py` | `SimConfig` defaults, parametrized validation table, matrix shape validation, `int` input casting |
| `tests/test_monte_carlo.py` | MC returns/bounds/seeds, `exus`/`gold`/`btc` correlations, inflation stream independence, `historic_lognormal_params` round-trip, `inflation_matrix=None` fallback |
| `tests/test_historic_returns.py`, `test_historic_returns_eur.py` | CHF & EUR matrices, stationary bootstrap wrap-around & joint alignment, PPP scaling, BTC copula, Wilson $N_{\text{eff}}$, Swiss-proxy segments |
| `tests/test_data_pipeline.py` | CSV monotonicity/positivity/gap checks, SNB CPI & JST real-GDP sanity pins, CHF PPP & retail cash pins, `src.__all__` integrity, byte-for-byte build sync (`test_generated_historic_returns_in_sync`), cohort slice alignment |
| `tests/test_pensions.py`, `test_cash_tent.py`, `test_rebalancing.py`, `test_spending.py`, `test_bracket_indexation.py` | Swiss Pillar 2/3a liquidations, AHV deductibility, cash interest floor, Cash Tent glidepath & Year-0 taxes, rebalancing (incl. Month-11 Threshold & bankruptcy guards), Smart Cash Buffer, spending models, CPI bracket homogeneity |
| `tests/test_tax_engine.py`, `test_tax_engine_at.py` | Swiss ESTV 2026 golden tables (`test_*_matches_estv_2026`), Austrian BMF 2026 golden table (`test_pension_matches_bmf_2026`, 13 pensions ≤ €0.13), statutory KESt/Regelbesteuerung/DA-1/bracket-cache tests |
| `tests/test_jurisdiction.py`, `test_austria_engine.py`, `test_cost_basis.py` | Jurisdiction dispatch, deflation rules, DA-1 credit, average-cost basis helpers, Austrian KESt, Illinois regula-falsi outflow solver, dividend distribution, health insurance real growth, full EUR run |
| `tests/test_metrics.py`, `test_safe_spending.py` | Pure post-processing metrics (`funded_outflows`, survival, timing, severity order, tax rates) and highest-safe-spending search (`reachable`, `capped`, strictness) |
| `tests/test_app.py` (`slow`) | Headless Streamlit `AppTest` smoke & regression suite for CH and AT, country switching, two-step allocation edits, PPP/MC calibration, TWR sync, US withholding, and safe-spending cache reuse |

---

## 7. Multi-Jurisdiction Design (Austria)

Functional requirements and design decisions: [PRD §6](prd_early_retirement_calc.md#6-austria-jurisdiction-country-switch).

### 7.1. Approach
A single `SimConfig.country` field (`"CH"` or `"AT"`) selects the jurisdiction. `run_simulation` calls `get_jurisdiction(config.country)` once and has zero `if country` branches; country-specific logic is isolated to `src/tax_engine*.py`, `src/jurisdiction.py`, `src/historic_returns*.py`, and the UI's country defaults/labels.

### 7.2. Jurisdiction Dispatch (`src/jurisdiction.py`) & Austrian Tax Engine (`src/tax_engine_at.py`)
* **`CountryDefaults` & `COUNTRY_DEFAULTS`**: Frozen table (`name`, `currency`, `pension_payments_per_year`, `bracket_indexation`, `cash_rate`) shared by `SimConfig` and `app.py`: `"CH"` (`CHF`, `13`, `1.0`, `0.01`), `"AT"` (`EUR`, `14`, `2/3`, `0.02`). `SUPPORTED_COUNTRIES = ("CH", "AT")`, `STATE_PENSION_AGE = 65`.
* **`Jurisdiction` (`typing.Protocol`) & `_BaseJurisdiction`**: Attributes `defaults` and `taxes_capital_gains` (`False` CH, `True` AT), plus eight methods: `year_0_liquid_wealth`, `pension_start_age`, `effective_monthly_pension`, `day_1_pension_payout`, `liquidate_pensions`, `latent_tax(..., unassessed_gains=None)`, `assess_annual_taxes(...)`, and `next_bracket_factors(...)`. Shared defaults live on `_BaseJurisdiction`; `Switzerland` overrides `pension_start_age` (`config.ahv_claiming_age`), `effective_monthly_pension` (`monthly_ahv_pension * ahv_claiming_factor`), and `day_1_pension_payout`.
* **`year_0_tax_assessment`**: Evaluates one-run Year-0 taxes (dividends, US dividends, `cash_rate` interest, pension if `start_age >= pension_start_age`, zero realized gains, unit bracket/inflation factors), driving `estimate_year_0_tax_breakdown` and `estimate_year_0_taxes`.
* **`src/tax_engine_at.py`**: Vectorized, scalar-in/scalar-out, positively homogeneous 2026 rules (`AT_INCOME_BRACKETS`, `calculate_income_tax_at`, `pensioner_credit_at`, `special_payments_tax_at`, `calculate_annual_taxes_at`, `KEST_RATE=0.275`, `KEST_RATE_BANK_INTEREST=0.25`, `HEALTH_SELF_INSURANCE_MONTHLY=565.25`, `HEALTH_SELF_INSURANCE_REAL_GROWTH=0.007`).

### 7.3. Cost-Basis Tracking & Austrian Engine Deltas
* **Average-cost basis (`_sell`, `_buy`, `_rebalance_to`)**: `cost_basis = liquid_assets.copy()` on Day 0; `NON_CASH_ASSETS = [0, 1, 3, 4]`; `cost_basis[:, ASSET_CASH]` is re-synced to cash every month and after EOY rebalancing so cash never generates gains. `_rebalance_to` books sells/buys and then assigns `liquid_assets[mask] = target_values` directly.
* **Dividends**: In CH (`taxes_capital_gains=False`), dividends step up equity cost basis (`cost_basis[:, US/Non-US] += holding * dividend_yield`); in AT (`taxes_capital_gains=True`), dividends move from equity sleeves to cash (basis unchanged) and fund the outflow via `_cash_spent_first` before shares are sold.
* **Outflow tax solver (`_solve_outflow_taxes`)**: `_outflow_sale_gain_profile` computes each run's sale gain fraction `g`, cash-first amount, and liquid cap. Since $h(S) = E + T(S) - S$ is continuous and strictly decreasing for both gains ($0 \le g \le 1$, $\text{slope}(T) \le 0.55 < 1$) and losses ($g < 0$, $\text{slope}(T) \le 0$), the engine brackets the root in $[E + \min(T(0), T(\text{cap})),\; E + \max(T(0), T(\text{cap}))]$ and runs vectorized Illinois-safeguarded regula falsi (1-ULP probe + midpoint fallback on float snap, `OUTFLOW_TAX_MAX_ITERS = 50`, ~4–10 iterations), executes `_sell`, and settles any rounding residual against cash.
* **EOY rebalance carry & Watermark**: Year-end rebalance gains store into `carried_taxable_gains` and are assessed next year (final year's EOY rebalance is untaxed). `Austria.latent_tax` deducts `0.275 * max(0, unassessed_gains)` where `unassessed_gains = carried_taxable_gains + intra_year_realized_gains + unrealized_gains` (0 on Day 0). Ending `net_worth` and success stay gross of latent KESt by design.
* **Cross-country sanity benchmark** (`1,000` stationary-bootstrap runs, `seed=42`, 45 yrs, start 45, 2.5M, 80k Static, 2k/mo pension, 50/30/10/5/5, 2% yield, Yearly, PPP 0%, 50% success target): CH success `90.6%` / median lifetime real taxes `3.51M` (at `us_dividend_withholding_rate=0`; `90.4%` with 15% DA-1 withholding); AT success `90.0%` / taxes `3.74M` (`KESt 3.44M`, `income_tax 0.11M`, `health_insurance 0.19M`).

### 7.4. Return Data in EUR (`src/historic_returns_eur.py`)
Generated by `scripts/build_historic_returns.py --currency EUR` from `data/usd_eur.csv`, `data/at_inflation.csv`, `data/at_cash_rate.csv`, and shared USD/CHF inputs ([README data table & warning](../README.md#data-sources--provenance)):
* **1958–2025**: Market BIS EUR/USD, Austrian CPI (Statistik Austria VPI 1958 from Dec 1959, BIS long CPI before), EUR Cash = PPP-translated Swiss savings rate $(1 + r_{\text{CH}})(1 + \pi_{\text{AT}})/(1 + \pi_{\text{CH}}) - 1$ through 1999 and ECB MIR household deposits from 2000.
* **1922–1957**: Swiss CPI chained onto Austrian CPI at Dec 1957; EUR/USD = Dec-1957 market rate × relative-PPP drift (Swiss vs. US CPI), interpolated geometrically; EUR Cash = Swiss savings rate as-is.
* **`HISTORIC_REAL_EUR_APPRECIATION = 0.0057`**: Derived over the full 1922–2025 window so the uniform monthly PPP adjustment is PPP-neutral on average across all 104 years.
* **Exports**: Same runtime API as `src/historic_returns.py` with `real_eur_appreciation` keyword, `ASSET_EUR_CASH`, `SWISS_PROXY_LAST_YEAR = 1957`, `CASH_SWISS_PROXY_LAST_YEAR = 1999`, `HISTORIC_YEAR_IS_SWISS_PROXY`, and `HISTORIC_YEAR_CASH_IS_SWISS_PROXY`.

### 7.5. UI Country Switch (`app.py`)
* **Globals**: `COUNTRY`, `IS_AT`, `CDEF`, `CCY`, `HIST` (per-country namespace wrapping `HistoricDataset`), `PENSION_LABEL`, `PRE_PENSION`, `CPI_NAME`, `CCY_NAME`.
* **Session-State Lifecycle**: Country switch resets `initial_liquid_wealth_input`, `ret_cash_pct`, `bracket_indexation_pct`, and MC calibration flags before widget creation (widgets read from Session State without `value=` to avoid Streamlit warnings). Shared widgets whose label or help changes across countries carry stable keys (`alloc_*_pct`, `annual_expenses`, `monthly_ahv_input`, `ret_btc_pct`). Country-only inputs (`COUNTRY_ONLY_INPUT_DEFAULTS`) are re-assigned in Session State on every run so they survive a CH ↔ AT round trip.
* **Data Dispatch & Hover Breakdown**: `_boot_matrices` / `_hist_matrices` read `_HISTORY[config.country].dataset` with `real_fx_appreciation=config.real_chf_appreciation` (`config.country` is part of the cache key). The **Taxes Paid (50th Pct)** bar hover splits the median total by each `tax_components` entry's average share across runs so component figures always sum to the bar total.

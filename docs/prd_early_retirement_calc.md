# Product Requirement Document (PRD): Early Retirement Simulator (Zurich · Austria)

## 1. Executive Summary
This financial simulator helps early retirees (FIRE — Financial Independence, Retire Early) in **Canton Zurich, Switzerland** and **Austria** test retirement readiness, withdrawal strategies, tax drag, and net worth trajectories over a multi-decade horizon (e.g., 50 years). Both jurisdictions run inside one local Streamlit application via the sidebar **Country** switch.

* **Data sources, provenance & Swiss-proxy warning**: [`README.md`](../README.md#data-sources--provenance)
* **Technical architecture, `SimConfig` & engine internals**: [`design_doc_early_retirement.md`](design_doc_early_retirement.md)

## 2. Target Audience & User Personas
* **Switzerland (Canton Zurich)**: Single individual, no dependents, no church tax, C permit or Swiss citizen (standard tax return), retiring early (age 30–65) with taxable investments, Pillar 2 (`Freizügigkeitskonto`), and Pillar 3a accounts.
* **Austria**: Single Austrian tax resident, no dependents, no church contribution (*Kirchenbeitrag*), already retired with taxable investments (all *Neuvermögen*) and a future Austrian state pension (§ 6).

## 3. Scope & Phasing
* **Phase 1 (Current): Post-Retirement Decumulation Only**. Simulation begins at retirement with user-specified initial balances and runs monthly steps with annual taxes, pensions, rebalancing, and spending rules.
* **Phase 2 (Future): Pre-Retirement Accumulation & Transition**. Employment income, RSUs/GSUs, active saving, voluntary Pillar 2 buy-ins, and Pillar 2 annuities (*Rente*).

**Phase 1 In-Scope**: Side-by-side Historic Backtesting, Stationary Bootstrapping, and Parametric Monte Carlo in CHF or EUR; 2026 Federal/Canton Zurich taxes, non-worker AHV, US dividend withholding & DA-1 credit, and Pillar 2/3a lump-sum withdrawals; 2026 Austrian taxes (KESt, Regelbesteuerungsoption, § 33 EStG, § 67 special payments, § 16 ASVG health self-insurance); Cash Tent, Smart Cash Buffer, and three spending strategies; configurable success criteria, Highest Safe Spending, failure timing, and cohort analysis.

**Phase 1 Out-of-Scope**: Pre-retirement accumulation, Pillar 2 annuities, real estate/mortgages, church tax, married/dependent tariffs, other Swiss cantons, and Austrian occupational pensions or cross-border moves (see §6.2).

---

## 4. Functional Requirements

### 4.1. Data Inputs

All sidebar inputs carry widget-level bounds matching `SimConfig` validation ([Design Doc §4](design_doc_early_retirement.md#4-data-models)). Switching **Country** resets country-specific defaults (liquid wealth, cash rate, bracket indexation, history-calibrated Monte Carlo defaults) while preserving shared inputs (asset allocation, expenses, pension, Bitcoin mean) and round-tripping country-only inputs (Pillar 2/3a, Municipal Multiplier, US withholding choice, Health Self-Insurance).

| Section | Input | Default (CH / AT) | Range / Options | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Top | **Country** | `Switzerland (Zurich)` | `Switzerland (Zurich)`, `Austria` | Switches currency (`CHF`/`EUR`), tax engine, history, and defaults |
| Demographics | **Retirement Age** | `40` | `30–65` | Civil status fixed to single, `0` dependents |
| Demographics | **Simulation Duration (Years)** | `50` | `10–70` | Horizon in years |
| Success Criteria | **Target Ending NW (% of Inflation-Adj. Start NW)** | `50.0%` | `≥ 0.0%` | `0.0%` = pure survival (`NW > 0`) |
| Success Criteria | **Find Highest Safe Spending** | `On` (`True`) | Checkbox | Runs safe-spending search per engine |
| Success Criteria | **Highest Safe Spending: Target Success (%)** | `95.0%` | `1.0–100.0%` | Disabled when checkbox is off |
| Initial Assets | **Taxable Liquid Wealth** | `2,450,000 CHF` / `3,000,000 EUR` | `≥ 0` | Allocated to target weights on Day 0 (AT: Day-0 basis = market value) |
| Initial Assets (CH) | **Pillar 2 (Freizügigkeitskonto)** | `450,000 CHF` | `≥ 0` | Hidden & forced `0` in AT |
| Initial Assets (CH) | **Number of Pillar 3a Accounts** | `5` | `0–5` | Hidden & forced `0` in AT |
| Initial Assets (CH) | **Balance per Pillar 3a Account (CHF)** | `20,000 CHF` | `≥ 0` | Equal across all accounts (`[bal] * count`); disabled when count = 0 |
| Target Allocation | **US / Non-US / Cash / Gold / Bitcoin (%)** | `50.0 / 30.0 / 10.0 / 5.0 / 5.0` | `0.0–100.0%` each | Must sum to `100.0%` (±0.01pp); AT labels Cash `EUR Cash` and notes Gold is a gold ETC in help |
| Rebalancing | **Frequency** | `Cash Tent` | `Cash Tent`, `Monthly`, `Quarterly`, `Yearly`, `Threshold`, `Never` | Conditional parameter shown for `Cash Tent` or `Threshold` |
| Rebalancing | **Tent Duration (Years)** / **Threshold Drift (%)** | `7` yrs / `1.0%` | `1–30` yrs / `≥ 0.0%` | Shown when `Cash Tent` / `Threshold` is selected |
| Withdrawal | **Smart Cash Buffer** | `On` (`True`) | Checkbox | Pauses rebalancing and spends cash first below after-tax watermark |
| Spending | **Spending Model** | `Vanguard Dynamic` | `Static`, `Dynamic (Floor & Ceiling)`, `Vanguard Dynamic` | Controls annual living expense formula |
| Spending | **Annual Base Expenses** | `85,000` (`CHF`/`EUR`) | `≥ 0` | Net living expenses (excl. taxes), today's money |
| Spending (Dynamic) | **Reduced Expense Floor (%)** / **Expanded Expense Ceiling (%)** | `85.0%` / `115.0%` | `≥ 0.0%` / `≥ Floor` | Shown for `Dynamic (Floor & Ceiling)` |
| Spending (Vanguard) | **Target Withdrawal Rate (%)** | Synced (`3.37%` CH / `3.37%` AT) | `≥ 0.0%` | Tax-inclusive TWR; bi-directionally synced with Annual Base Expenses; disabled while allocation ≠ 100% |
| Spending (Vanguard) | **Max Annual Cut / Floor (%)** / **Max Annual Raise / Ceiling (%)** | `5.0%` / `5.0%` | `0.0–100.0%` / `≥ 0.0%` | Shown for `Vanguard Dynamic` |
| Income, Yield & Fees | **Expected Monthly Pension at age 65** | `2,000` (`CHF`/`EUR`) | `≥ 0` | Paid `13×/yr` in CH (incl. 13th AHV; scaled by claiming age), `14×/yr` gross in AT (ASVG) |
| Income, Yield & Fees (CH) | **AHV Claiming Age** | `65` | `63–70` | Early (`-6.8%/yr`) or deferred (`+5.2%..+31.5%`); hidden in AT |
| Income, Yield & Fees | **Dividend Yield (%)** | `1.5%` | `0.0–99.9%` | Applied to US and Non-US equity holdings |
| Income, Yield & Fees | **Annual Portfolio Fee / TER (%)** | `0.20%` | `0.00–5.00%` | Monthly drag on invested non-cash sleeves & Pillar 2/3a across all 3 engines (Cash exempt) |
| Income, Yield & Fees (CH) | **US Dividend Withholding Tax** | `US-domiciled (15% withheld, DA-1 credit)` | US-domiciled, Ireland ETF, Ignore | Hidden in AT (assumed fully credited against KESt) |
| Currency / PPP | **Real CHF/EUR Appreciation beyond PPP (%/yr)** | `0.00%` | `-1.00%` to `+2.00%` (step `0.01%`) | Rendered *above* MC section so it drives MC foreign-asset defaults |
| Monte Carlo | **Inflation Mean (%)** / **Volatility (%)** | History (`1.8%` / `3.6%` CH) | `≥ -99.0%` / `≥ 0.0%` | Derived from selected home-currency CPI (`1922–2025`) |
| Monte Carlo | **US / Non-US / Gold Nominal Mean (%)** | History at PPP (`12.1 / 10.1 / 5.4%` CH) | `≥ -99.0%` | Auto-tracks PPP slider unless manually edited by user |
| Monte Carlo | **CHF/EUR Cash Nominal Mean (%)** | `1.0%` CH / `2.0%` AT | `≥ -99.0%` | Forward-looking assumption; also drives Year-0 tax estimate (AT: ECB MIR Sep 2026) |
| Monte Carlo | **Bitcoin Nominal Mean (%)** / **Volatility (%)** | `7.0%` / `50.0%` | `≥ -99.0%` / `≥ 0.0%` | Applied across all three simulation engines |
| Monte Carlo | **Equities / Gold Volatility (%)** | History (`20.6%` / `15.3%` CH) | `≥ 0.0%` | Annualized log-return volatility (`Equities` = average of US & ex-US log-vol) |
| Monte Carlo | **Bitcoin–Equity Correlation ($\rho$)** | `0.50` | `-0.50` to `0.90` | Monthly log-return copula across all three engines |
| Monte Carlo | **Number of Monte Carlo Runs** / **Number of Bootstrapping Runs** | `1,000` / `1,000` | `100–10,000` | Number of stochastic paths |
| Monte Carlo | **Stationary Bootstrap Mean Block Length (Years)** | `5` | `1–15` | Politis–White optimal macro block length |
| Monte Carlo | **Random Seed** | `42` | `≥ 0` | Reproducible seed for MC, Bootstrapping, and synthetic Bitcoin |
| Tax Location (CH) | **Municipal Multiplier (Steuerfuss, %)** | `119.0%` | `≥ 0.0%` | Zurich City default; cantonal multiplier fixed at `95%` (2026) |
| Tax (CH & AT) | **Tax Bracket Indexation (% of CPI)** | `100%` CH / `66.7%` AT | `0.0–100.0%` | CH: step `5%`; AT: step `0.1%` (§ 33a EStG ⅔ automatic) |
| Tax (AT) | **Health Self-Insurance (EUR/month, § 16 ASVG)** | `565.25 EUR` | `≥ 0.0` | 2026 ÖGK rate; help notes `€83.49/mo` § 19a opting-in alternative |
| Tax (AT) | **Health Insurance Real Growth (%/yr above CPI)** | `0.70%` | `-5.00%` to `+5.00%` | Tracks wage-based *Höchstbeitragsgrundlage* |

#### Input Behavior Details
* **Rebalancing & Cash Tent**: `Cash Tent` starts Year 0 with a cash buffer of `min(100%, tent_duration_years × (Annual Base Expenses + Estimated Year-0 Taxes) / Starting Liquid Wealth)` and linearly glides down to the base cash allocation over `tent_duration_years`, reaching base weights after exactly `tent_duration_years`. `Monthly`, `Quarterly`, `Yearly`, `Threshold` (any sleeve drifts beyond threshold), and `Never` rebalance as named.
* **Smart Cash Buffer & After-Tax Watermark**: When enabled and **after-tax net worth** falls below inflation-adjusted **after-tax starting net worth**, rebalancing is skipped and outflows draw from cash first before selling other assets. "After-tax" deducts latent taxes on locked/unassessed gains (CH: deferred Pillar 2/3a capital withdrawal tax under the payout schedule; AT: `27.5%` latent KESt on net unassessed gains) so paying scheduled withdrawal tax is never mistaken for a market downturn. The same watermark drives Dynamic Floor & Ceiling spending and `Yrs Below`; Vanguard Dynamic and the ending-wealth success criterion use gross net worth.
* **Spending Models**:
  * **Static**: Base expenses grow strictly with cumulative CPI.
  * **Dynamic (Floor & Ceiling)**: Scales inflation-adjusted base expenses by `Floor %` when below the after-tax watermark, and by `Ceiling %` (enforced `≥ Floor %`) when above.
  * **Vanguard Dynamic**: Recomputes annual net living expenses as `(Annual Base Expenses / Starting Net Worth) × max(0, Current Gross NW)`, clamped within `[−Floor %, +Ceiling %]` of prior year's inflation-adjusted living expenses. The UI's **Target Withdrawal Rate (%)** represents tax-inclusive total Year-0 outflow (`(Expenses + Estimated Year-0 Taxes) / Starting NW`) and syncs bi-directionally with Annual Base Expenses so taxes are never double-counted.
* **Monte Carlo Calibration & Reference Success Rates**: US, Non-US, and Gold means and log-volatilities, plus inflation mean/std, are derived at runtime from the selected 1922–2025 home-currency history (`historic_lognormal_params`, with foreign sleeves rescaled by `ppp_adjusted_annual_returns` to match the PPP slider): in CHF at `0.00%` PPP, US `≈ 12.1%`, ex-US `≈ 10.1%`, gold `≈ 5.4%` (at `+0.70%` raw history: `11.3% / 9.4% / 4.7%`), equity log-vol `≈ 20.6%`, gold log-vol `≈ 15.3%`, inflation `1.8% ± 3.6%`. Every MC input's help text quotes its historic counterpart. At the CHF app defaults (`1,000` runs, `seed=42`, `PPP=0.00%`, `0.20%` TER, 13th AHV, DA-1 credit), Monte Carlo success is **`87.5%`** under Static spending (`83.2%` at `+0.70%` PPP) and **`96.4%`** under Vanguard Dynamic (`94.3%` at `+0.70%` PPP); without US withholding: `87.8% / 83.7%` and `96.5% / 94.6%`.

---

### 4.2. Calculation Logic (Switzerland)

The simulator runs monthly steps with annual tax and spending evaluations at Year-End (Month 11):

#### A. Income Tax (Zurich & Federal, 2026)
* **Taxable income** (`max(0, declared_dividends + interest + annual_ahv_received - ahv_contrib)`), assessed on pre-rebalance holdings held during the year:
  * Equity dividends: `(US Stocks + Non-US Stocks) × dividend_yield`.
  * Cash interest: `CHF Cash × max(0.0, realized_cash_ret)`, where `realized_cash_ret` compounds the 12 monthly cash returns of the year (`config.cash_rate` on Year-0 Cash Tent weights is used for Year-0 pre-estimates).
  * Pillar 1 (AHV) pension from `ahv_claiming_age` (`13 × effective_monthly_ahv × inflation_factor`), fully taxable.
  * Less mandatory non-worker AHV/IV/EO contributions (`ahv_contrib`) before age 65, fully deductible under **Art. 33 Abs. 1 lit. d DBG** and **§ 31 Abs. 1 lit. d StG ZH**.
* **Tariffs**: 2026 statutory single-filer tables — Federal **Art. 36 Abs. 1 DBG** capped at the constitutional **11.5%** ceiling (**Art. 128 BV**: `min(tariff(x), 0.115 × x)`), and Canton Zurich **§ 35 Abs. 1 StG ZH** base rate multiplied by `cantonal_multiplier (0.95) + municipal_multiplier (1.19 Zurich City)`. Verified against the official 2026 ESTV tax calculator for Zurich City (wealth tax within CHF 1; income & capital withdrawal taxes within CHF 1–4). Omitted (< CHF 25/yr and breaks positive homogeneity): CHF 100/1,000 taxable-base flooring, Art. 36 Abs. 3 DBG CHF 25 minimum, and CHF 24 Zurich personal tax.
* **Private Capital Gains**: 100% tax-free in Switzerland (cost basis is tracked for reporting/shared-engine consistency but never taxed).
* **US Dividend Withholding Tax & DA-1 Credit** (DBA CH-US Art. 10 Abs. 2 lit. b, W-8BEN):
  * Default **15%** withheld on US Stocks dividends (`US Stocks × dividend_yield`), reported as `us_withholding_tax` and paid with annual taxes.
  * **US-domiciled (`us_withholding_credit=True`, default)**: Dividends declared gross and withholding credited against Swiss income tax (SR 672.201, form DA-1) up to `min(withholding, min(us_dividends, taxable_income) × income_tax / taxable_income)` whenever annual withholding is `≥ CHF 100` (fixed nominal threshold; below CHF 100, dividends are taxed net with zero credit). Credited amount reduces `income_tax` and is recorded in `tax_details["foreign_tax_credit"]`.
  * **Ireland-domiciled ETF (`us_withholding_credit=False`)**: 15% lost inside the fund; investor taxed on net dividends with zero credit.
  * **Ignore (`us_dividend_withholding_rate=0`)**: No withholding tax.
  * *Simplifications*: same-year credit, no deductible asset-management costs in the *Maximalbetrag*, no withholding on non-US dividends or inside Pillar 2/3a.

#### B. Wealth Tax (Zurich, 2026)
* Assessed on year-end taxable liquid wealth minus current-year living expenses (`max(0, total_liquid_end - current_expenses)`). Pillar 2 and Pillar 3a are exempt until withdrawn.
* Progressive **§ 47 Abs. 1 StG ZH** base tariff (tax-free up to CHF 81,000) multiplied by `cantonal_multiplier + municipal_multiplier`.

#### B2. Tax Bracket Indexation ("Kalte Progression")
* All franc-denominated thresholds (Federal income, Zurich income, Zurich wealth, derived capital withdrawal tax, and AHV non-worker table) index annually to realized CPI per **Art. 39 DBG** and **§ 48 StG ZH**, scaled by `bracket_indexation` (default `100%`). Freezing brackets at `0%` raises median lifetime real taxes by roughly **6–14%** over 50 years at app defaults.
* **Deflation high-water mark** (**Art. 39 Abs. 2 DBG**, **§ 48 StG ZH**): Brackets are never lowered in deflation; the bracket factor equals the running maximum of the `bracket_indexation`-weighted CPI level. Tax rates and *Steuerfuss* multipliers are never indexed.

#### C. Swiss Three-Pillar System
* **Pillar 1 (AHV)**:
  * **Non-worker contributions (`current_age < 65`)**: Official **2027 Art. 28 Abs. 1 AHVV (`AS 2026 541`, effective 1 Jan 2027) / Merkblatt 2.03** table on `taxable_wealth + 20 × annual_pension` (base `541 CHF` `< 360k`, `657.20 + 106/50k` from `360k` to `1.76M`, `3,625.20 + 159/50k` up to max `27,050 CHF` at `9.16M+`) plus the **5% SVA Zürich administrative surcharge** (`568.05–28,402.50 CHF/yr`), fully deductible from taxable income. Obligation runs strictly until statutory reference age `65` (**Art. 3 Abs. 1 AHVG**) even when claiming AHV early at 63–64 (where the early AHV payout counts in the `20×` pension-income base per WSN), and ends at 65 even when deferring AHV past 65.
  * **Pension payout (`current_age ≥ ahv_claiming_age`, ages `63–70`)**: Base monthly pension at age 65 (`monthly_ahv_pension`, CPI-indexed from Year 0) scaled by statutory claiming factors (**Art. 39–40 AHVG / Art. 55ter & 56 AHVV / Merkblatt 3.04**: `63: −13.6%`, `64: −6.8%`, `65: 0%`, `66: +5.2%`, `67: +10.8%`, `68: +17.1%`, `69: +24.0%`, `70: +31.5%`) and paid **`13×/yr`** (12 regular + **13th AHV pension** effective Dec 2026, **Art. 34ter AHVG**), credited evenly across the year (`13/12 × effective_monthly` per month) to CHF Cash and taxed annually as income.
* **Pillar 2 (`Freizügigkeitskonto`)**: Grows 100% in equities (proportional to target US/Non-US equity weights, or 50/50 if target equity weight is 0%). Liquidated as a lump sum at age 65 (or Year 0 Month 0 if starting at `≥ 65`), regardless of `ahv_claiming_age`.
* **Pillar 3a**: Up to 5 equal-balance equity accounts liquidated sequentially at ages `60..64` (max 1 account/year; all remaining accounts liquidate together with Pillar 2 at age 65, or Year 0 Month 0 if starting at `≥ 65`).
* **Capital Withdrawal Tax (*Kapitalleistungen aus Vorsorge*)**: Deducted immediately at source (using start-of-year brackets; net proceeds clear any negative cash bridge debt first before investing surplus across target weights):
  * Federal (**Art. 38 DBG**): `1/5` of the ordinary federal income tariff (including the 11.5% cap).
  * Zurich (**§ 37 StG ZH**): Rate of a notional annual pension `C / 20` applied to `C`, with a **2% minimum simple tax**: `max(0.02 × C, 20 × T_ZH(C / 20)) × (cantonal_multiplier + municipal_multiplier)` (≈ `4.82%` on CHF 100k, ≈ `10.95%` on CHF 1M in Zurich City).

#### D. Investment Returns & Inflation
All three simulation engines run side by side over **1922–2025** (`104` years, `1,248` months), with inflation modeled explicitly so expenses and pensions compound nominally:
* **Historic Backtesting**: Replays all `104 - duration + 1` contiguous historical cohorts (returns and CPI) adjusted by the PPP slider, paired with Gaussian-copula synthetic Bitcoin.
* **Historic Bootstrapping**: Politis–Romano (1994) stationary bootstrap (geometric block lengths, mean `block_size_years`, circular wrap-around `2025 → 1922`) jointly resampling returns and CPI with uniform year inclusion probability `1/104`, paired with Gaussian-copula Bitcoin.
* **Parametric Monte Carlo**: Ito-corrected lognormal monthly returns with cross-asset shock coupling (`US/Non-US` $\rho = 0.75$, `Gold` at historic home-currency annual correlation — CHF `+0.08`, EUR `−0.03`, `Bitcoin` $\rho = \text{btc\_equity\_corr}$), constant geometric cash return, and independent normal annual inflation (`seed + 10_000`).

Full dataset provenance and attribution: [`README.md`](../README.md#data-sources--provenance). Mathematical formulas and pipeline details: [Design Doc §3.3](design_doc_early_retirement.md#33-return-generators--data-pipeline).

#### E. Ongoing Portfolio Fee Drag (TER / Custody)
* `annual_fee_rate` (UI default `0.20%/yr`, `SimConfig` default `0.0`) applies uniformly across all three simulation engines and both jurisdictions as a multiplicative monthly drag `(1 - annual_fee_rate)^(1/12)` on invested non-cash sleeves (`US Stocks`, `Non-US Stocks`, `Gold`, `Bitcoin`) and locked `Pillar 2` / `Pillar 3a` funds. `Cash` is exempt. Because fund TER is internal to NAV, cost basis is unchanged (naturally lowering unrealized gains in Austria) and annual deducted fees are tracked separately in `fees_paid` (never counted as cash outflow/expenses).

---

### 4.3. Outputs & Visualizations

#### Headline Row & Display Currency Toggle (Above Columns)
* **Starting NW & Display Currency Toggle**: Shown once at the top alongside a global **Display Currency** radio (`Real (Today's money)` default vs. `Nominal (Future money)`). In Real mode, every monetary chart and the Year-by-Year Inspector deflate each run by its own realized cumulative CPI so percentiles and medians reflect true purchasing power; switching to Nominal restores unadjusted future currency values instantaneously from cached runs.
* **Year-0 Taxes Row**: Deterministic Year-0 pre-estimate (`estimate_year_0_tax_breakdown`): **Annual Taxes (Year 0)** (hover shows component breakdown and average income tax rate), **Effective Tax Rate (Year 0)** (`taxes / (expenses + taxes)`), **Gross Withdrawal Rate (Year 0)** (`(expenses + taxes) / starting NW`), and in CH **US Withholding (Year 0)** with DA-1 credit delta (`Ignored` if rate = 0). If retirement starts at `≥ 60` with a Day-1 Pillar 2/3a payout, **Capital Withdrawal Tax (Day 1)** appears separately (deducted before investment, so excluded from Annual Taxes Year 0 and Year-0 rates, while included in simulated Year-0 `taxes_paid`).

#### Per-Engine Column KPIs (`Historic Backtesting`, `Historic Bootstrapping`, `Monte Carlo`)
* **TL;DR Status** (`classify_outcome`): Based on the **median of per-run real final net worth**, capping any path that ever hit `NW ≤ 0` at `0` so post-65 pensions cannot mask earlier ruin:
  * **BROKE**: Median real final NW `≤ 0`.
  * **SHORTFALL**: Median real final NW `> 0`, but `≤ target` (`success_pct%` of starting NW).
  * **DEAD**: Median real final NW `> target`, but `< 3×` starting NW.
  * **RICH**: Median real final NW `> target` and `≥ 3×` starting NW (`RICH_MULTIPLE = 3.0`).
* **Probability of Success**: % of runs that *both* never depleted (`NW > 0` every year) *and* ended strictly above target (`Success + Depletion + Final Shortfall = 100%`). Historic Backtesting displays $N_{\text{cohorts}}$, **Effective Sample Size ($N_{\text{eff}} = T / D$)**, and the **90% two-sided Wilson confidence interval** (other columns reserve matching vertical space).
* **Highest Safe Spending (`{target}%`)**: Largest Annual Base Expenses (multiple of `1,000`, taxes on top) reaching at least the configured target success rate on the same return paths (under Vanguard Dynamic, target rate scales with expenses). Displays delta vs. current expenses, Year-0 outflow & coverage on hover, `Not reachable` if even `0` misses, and `≥` if capped at spending the full starting net worth in one year.
* **Effective Tax Rate (Lifetime)**: Median across runs of lifetime real funded taxes / lifetime real funded `(expenses + taxes)`, with lifetime real tax (and CH US withholding / DA-1 credit) totals on hover.
* **Outflow & Failure Timing KPIs**: **Avg Years Below Start NW** (after-tax watermark), **Depletion Rate (`NW ≤ 0`)** (tooltip decomposes Total Depletion, Pre-AHV Liquid Depletion `< 65`, and Target Shortfall), **Depletion Age (`Min / Med`)**, **Shortfall Rate (`Real NW ≤ Target`)**, **Shortfall Age (`Min / Med`)**, **Median Ending NW (Real & Nominal)**, **Median Total Withdrawals (Real & Nominal)**, **Pre-AHV / Pre-Pension Outflow (`< pension_start`)**, and **Post-Pension Outflow (`pension_start+`)**. All outflow KPIs and withdrawal charts count **funded outflows only** (`metrics.funded_outflows` excludes unpaid deficits of depleted runs).

#### Per-Engine Charts & Tables (Unified Retirement Age Axis `start_age .. start_age + duration - 1`)
Monetary charts (1, 3, 4, 7) follow the global **Display Currency** toggle (default **Real / Today's CHF or EUR**; switchable to **Nominal**).
1. **Net Worth Trajectory**: Faint individual paths (all cohorts for Backtesting; first 100 for Bootstrapping/MC), bold envelopes (`[0, 25, 50, 75, 100]` labeled Min/Max Across Cohorts for Backtesting; `[5, 25, 50, 75, 95]` for Bootstrapping/MC), and dashed **Start NW (Today's CHF/EUR)** (Real) or **Inflation-Adj Start NW** (Nominal).
2. **Portfolio Survival by Age**: Kaplan–Meier curves — **Solvent (`NW > 0`)**, **Liquid Solvent (`Liquid > 0`)** (CH only), and **Above Target (`{success_pct}% Start NW`)** (% of **all** paths that have never depleted up to each age and whose real net worth exceeds target), with dashed **Age 65** (and, in CH when `ahv_claiming_age ≠ 65`, a second dotted **Age {ahv_claiming_age} (AHV)**) markers when crossed.
3. **Income vs Required Cash**: Stacked bars of median Dividends, Cash Interest, State/AHV Pension, and Capital Sold (median funded outflows minus other inflows) vs. **Start Withdrawal (Real)** / **Inflation-Adj Start** reference.
4. **Annual Withdrawal Breakdown**: Stacked bars of median funded Living Expenses and Taxes Paid (hover breaks down Taxes Paid by average component share so components always sum to the bar), overlaid with stacked lines for the bad-case path (**Worst Cohort** in Backtesting, **5th Pct** path in Bootstrapping/MC) and the starting withdrawal reference.
5. **Withdrawal Rate**: Envelopes/percentiles (colors inverted across all engines so lower rates stay favorable) of net funded portfolio withdrawals `max(0, funded expenses + funded taxes - pension) / max(1, beginning-of-year NW)` (capped at 25% y-axis max).
6. **Tax Rates**: Median (`50th Pct`) **Effective Tax Rate** (`funded taxes / funded (expenses + taxes)`) vs. **Average Income Tax Rate** (CH: net income tax after DA-1 / `taxable_income`; AT: `(income_tax + kest) / taxable_income`), with pension age marker(s).
7. **Asset Allocation Development**: Stacked area chart of median sleeve balances (`CHF/EUR Cash`, `US Stocks`, `Non-US Stocks`, `Gold`, `Bitcoin`, and CH-only `Pillar 2 & 3a`) in the active display currency.
8. **Cohort / Run Analysis Tables**: Top 10 Best (sorted by `Final NW (Real)` descending) and Top 10 Worst (ranked by outcome severity: **Depleted** earliest first → **Failed** lowest final real NW → **Recovered** most years in shortfall → **Never breached** lowest final real NW; ties broken by lowest final real NW). Columns with native hover tooltips: `Cohort`/`Run`, `Outcome`, `Depletion Age`, `Yrs in Shortfall`, `Shortfall Age`, `Final NW (Real)`, `Final NW (Nom)`, `Min NW (Real)`, `Yrs Below`.
9. **Year-by-Year Path Inspector (Full-Width, Below Columns)**: Lets the user pick any simulation engine and either a representative preset (**Worst**, **Weak P10**, **Median P50**, **Strong P90**, **Best**) or any **Custom Cohort / Run**, showing summary KPIs and a full year-by-year financial statement (Age, Year/Calendar Year, CPI %, Start NW, Dividends, Interest, Pension, Expenses, active tax component columns, Total Taxes, Fees (TER) when `> 0`, Liquid/Pillar 2 & 3a/End NW, Withdrawal Rate %, Effective Tax Rate %, and Status `OK` / `Below Watermark` / `Depleted`) in the active Real/Nominal display currency.

---

## 5. Non-Functional Requirements
* **Privacy & Local Execution**: Runs entirely locally; no financial data is transmitted externally.
* **Extensibility**: Decoupled importable `src/` package (`from src import SimConfig, run_simulation`) independent of Streamlit (`app.py`).
* **Performance**: Vectorized NumPy execution runs 1,000-path × 50-year simulations in sub-second time (under ~0.3 s per engine).

---

## 6. Austria Jurisdiction (Country Switch)

Technical design and implementation details: [Design Doc §7](design_doc_early_retirement.md#7-multi-jurisdiction-design-austria).

### 6.1. Design Decisions
| # | Topic | Decision |
| :--- | :--- | :--- |
| 1 | App architecture | One app, one engine, one metrics module, one test suite (`country="CH" \| "AT"`). |
| 2 | Health self-insurance (§ 16 ASVG) | Always charged until state pension starts (no toggle; editable monthly amount, default `€565.25/mo` 2026, CPI + `0.70%/yr` real wage growth). |
| 3 | Tax regime of holdings | All securities treated as *Neuvermögen* (no *Altvermögen* grandfathering input). |
| 4 | Day-0 cost basis | Zero unrealized gains at start: initial cost basis equals Day-0 market value for every sleeve. |
| 5 | Gold | Held as a **gold ETC** taxed at `27.5%` KESt and included in the loss-offset pool (no 1-year physical-gold exemption). |
| 6 | State pension input | Single user input: **monthly gross pension from age 65, paid 14×/yr** (no Pensionskonto / Korridor pension). |
| 7 | Bracket indexation & cash defaults | Default `66.7%` (⅔ automatic under § 33a EStG) and `2.0%` EUR cash rate (ECB MIR Sep 2026). |
| 8 | Selling order & after-tax watermark | Proportional selling after distributed dividends and (when a year-end rebalance follows) cash are spent first; after-tax watermark deducts latent KESt (`27.5%`) on net unassessed gains. |
| 9 | Historical EUR data | Full `1922–2025` window using Swiss CPI/cash + PPP-implied EUR/USD for `1922–1957` and PPP-translated Swiss cash for `1958–1999`, prominently disclosed as Swiss-data stand-ins ([README](../README.md#data-sources--provenance)). |

### 6.2. Persona & Scope
* Single Austrian tax resident, no dependents, no church contribution, already retired. Single nationwide tax tariff (no regional multipliers).
* **Out of scope**: Austrian occupational/private pensions (*Abfertigung Neu*, *Pensionskasse*, *Zukunftsvorsorge*), real estate, cross-border exit taxation, *Ausgleichszulage*, reduced § 76 ASVG applications, non-reporting funds (*Nicht-Meldefonds*), foreign withholding-tax credit mechanics (assumed fully creditable against 27.5% KESt), and *SV-Rückerstattung* negative tax.

### 6.3. Key Differences vs. Switzerland
All Austrian sidebar defaults and labels appear in §4.1. Key rule differences:
* **No wealth tax** (abolished 1994), **no AHV**, **no Pillar 2 / 3a** (positive balances rejected by `SimConfig`).
* **Capital gains & distributions**: `27.5%` flat KESt on realized non-cash gains and equity dividends (`25%` on bank interest), with in-year loss offset and the **Regelbesteuerungsoption**.
* **Pre-pension mandatory cost**: § 16 ASVG health self-insurance (`€6,783/yr` in 2026, not tax-deductible, for life if pension = 0) instead of deductible AHV non-worker contributions.
* **Pension taxation**: 14 monthly payments with 6% health contribution (capped at `€6,930`/payment), § 33 progressive tariff, § 67 special-payment bands, and *Pensionistenabsetzbetrag*.
* **Deflation bracket rule**: Negative inflation years are skipped (never clawed back), rather than Switzerland's CPI high-water mark.

### 6.4. Calculation Logic (Austria)

#### A. Capital Income Tax — KESt
* **Dividends / distributing Meldefonds**: `(US Stocks + Non-US Stocks) × dividend_yield` taxed at **27.5%**. Dividends are distributed from equity sleeves into EUR Cash at year-end (equity balance drops, cost basis unchanged) and fund the outflow before any shares are sold.
* **Realized capital gains**: Every sale of US Stocks, Non-US Stocks, Gold ETC, or Bitcoin realizes `proceeds × (1 − basis / value)` under the average-cost method (*gleitender Durchschnittspreis*), taxed at **27.5%**.
* **EUR Cash interest**: `EUR Cash × max(0.0, realized_cash_ret)`, taxed at **25%** (§ 27a Abs. 1 Z 1 EStG).
* **In-year loss offset (§ 27 Abs. 8 EStG)**: Realized losses offset realized gains and dividends within the same calendar year (`27.5%` pool only; bank interest excluded). No loss carry-forward across years.
* **Settlement & outflow solver**: All KESt is settled at Month 11. Because the year-end sale realizes gains or losses affecting the same year's tax, the engine solves `sale = expenses + taxes(gains_so_far + gain(sale))` via vectorized Illinois-safeguarded regula falsi (convergent for both gains and steep capital losses) and settles any tiny rounding residual against cash. Gains/losses from the subsequent year-end rebalance carry into next year's pool.
* **Cash-first before year-end rebalance**: Under `Monthly`, `Quarterly`, `Yearly`, and `Cash Tent` rebalancing, positive EUR Cash (e.g., state pension and interest) funds the outflow before selling holdings so cash is never recycled through a taxed sell-and-buy-back. Under `Threshold` and `Never`, selling stays proportional (Smart Cash Buffer downturn runs still spend cash first). At app defaults (`1,000` bootstrap runs, 50 years, `€3.0M`, `€85k`, `€2k/mo` pension, `0.20%` TER, Cash Tent, Vanguard Dynamic), median real lifetime taxes are `€4.53M`, median real ending NW `€10.7M`, success `98.2%` (`€5.24M` taxes under Yearly + Static).
* **Regelbesteuerungsoption (§ 27a Abs. 5 EStG)**: Every year the engine evaluates both (a) flat KESt (`27.5%` pool + `25%` interest + progressive tax on pension) and (b) progressive tariff on pension + pool + interest together, applying the lower total (all-or-nothing, same-year timing; e.g., `€30k` gains with no other income pays `≈ €4.1k` progressive vs. `€8.25k` flat).

#### B. Progressive Income Tax (§ 33 EStG, 2026 Tariff)
| Taxable income (EUR) | Marginal rate |
| :--- | :--- |
| 0 – 13,539 | 0% |
| 13,539 – 21,992 | 20% |
| 21,992 – 36,458 | 30% |
| 36,458 – 70,365 | 40% |
| 70,365 – 104,859 | 48% |
| 104,859 – 1,000,000 | 50% |
| > 1,000,000 | 55% (until 2029) |

* **Regular pension (`12 × monthly`)**: Deducts the **6%** health contribution (capped at the 2026 *Höchstbeitragsgrundlage* of `€6,930`/payment, max `€415.80`), taxed at the § 33 tariff minus the **Pensionistenabsetzbetrag** (`€1,020` up to `€21,614`, phasing out linearly to `0` at `€31,494`; cannot make tax negative).
* **Special payments (`13th/14th`, `2 × monthly`, § 67 Abs. 1 EStG)**: Tax-free if *Jahressechstel* (`2 × monthly gross`) `≤ €2,615` (*Freigrenze*, i.e., pensions up to `€1,307.50/mo`); otherwise `0%` on the first `€620`, `6%` on the next `€24,380`, `27%` on the next `€25,000`, `35.75%` on the next `€33,333.33`, and the remainder at the regular tariff. Verified against the official 2026 BMF Brutto-Netto-Rechner across 13 monthly pensions from `€1,100` to `€95,000` (within `€0.13`).
* **Indexation (§ 33a EStG)**: All euro thresholds scale via `f_t = f_{t-1} × (1 + bracket_indexation × max(0, π_t))` (default `bracket_indexation = 2/3`; negative inflation years skipped).

#### C. No Wealth Tax, No Capital Withdrawal Tax, No AHV
Wealth tax, AHV non-worker contributions, and Pillar 2/3a withdrawal tax are `0`; liquid wealth equals total net worth.

#### D. Health Self-Insurance (§ 16 ASVG)
* Charged from retirement until age 65 (or for the full horizon if state pension = 0). Default `€565.25/mo` (`€6,783/yr`, 2026 ÖGK), editable (`€83.49/mo` § 19a opting-in with marginal job noted in UI help), not tax-deductible, indexed by `CPI × (1 + health_insurance_real_growth)^year` (default `+0.70%/yr` reflecting HBGL 2010–2026 `+3.3%/yr` vs. CPI `+2.6%/yr`). Replaced from age 65 by the 6% contribution withheld from the pension.

#### E. State Pension
* Single gross monthly input from age 65 paid `14×/yr` (credited monthly as `14/12 × monthly`, CPI-indexed from Year 0), with 6% health contribution and § 33 / § 67 tax assessed at year-end.

#### F. Investment Returns in EUR
* All three engines run on EUR series (`src/historic_returns_eur.py`, 1922–2025) with Austrian CPI and `HISTORIC_REAL_EUR_APPRECIATION = 0.57%/yr`.
* Because no usable Austrian series exist before 1958 (or retail cash before 2000), `1922–1957` uses Swiss CPI/cash with PPP-implied EUR/USD and `1958–1999` uses PPP-translated Swiss cash — see the canonical provenance table and warning in [`README.md`](../README.md#data-sources--provenance) and composite construction details in [Design Doc §7.4](design_doc_early_retirement.md#74-return-data-in-eur-srchistoric_returns_eurpy).

### 6.5. Outputs (Austria Mode)
* Reuses all §4.3 charts and KPIs with Austrian labels (`EUR`, `State Pension`, `Pre-Pension`, `Age 65 (State Pension)`), a prominent Swiss-data warning banner above the results, and `Liquid Solvent` / Pre-AHV liquid-depletion lines hidden (no locked pillars).
* Reports `tax_components` (`income_tax`, `kest`, `health_insurance`), `tax_details["taxable_income"]`, and cost-basis outputs (`realized_gains`, `unrealized_gains`, `cost_basis_by_class`).
* **After-tax watermark**: Deducts `27.5% × max(0, carried_gains + intra_year_realized_gains + unrealized_gains)`. Equals gross starting net worth on Day 0.
* **Ending net worth is gross of latent KESt by design**: Success, TL;DR, ending-NW metrics, and cohort tables do *not* deduct latent KESt on unrealized gains or final-year carried rebalance gains (`~18%` of median ending NW at app defaults in Historic Backtesting).

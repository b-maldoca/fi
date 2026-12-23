"""Pure post-processing of `run_simulation` output used by the Streamlit UI.

Kept separate from `app.py` so the success criterion, the TL;DR classification,
and the withdrawal-rate reconstruction are defined once and unit-tested, rather
than re-implemented inline in several UI helpers.
"""
import numpy as np

# TL;DR "RICH" threshold: median real ending net worth >= 3x the starting net worth.
RICH_MULTIPLE = 3.0

# Same deflation clamp as `run_simulation`, so reported real values are consistent
# with the inflation factors the engine actually applied.
_MIN_INFLATION_STEP = 0.01


def cumulative_inflation(inflation_matrix: np.ndarray) -> np.ndarray:
    """Cumulative price level per run and year, shape (num_runs, duration_years)."""
    return np.cumprod(np.maximum(_MIN_INFLATION_STEP, 1.0 + np.asarray(inflation_matrix, dtype=float)), axis=1)


def compute_success_mask(
    final_net_worth: np.ndarray,
    initial_net_worth: float,
    inflation_matrix: np.ndarray,
    success_pct: float,
    net_worth_history: np.ndarray | None = None,
) -> np.ndarray:
    """Runs that never depleted (`NW > 0` every year) and whose final NW exceeds `success_pct`% of inflation-adjusted start.

    Each run is compared against its *own* realized price level, so a run with high
    inflation needs a higher nominal ending balance. `success_pct == 0` means
    "never hit NW <= 0 and ending net worth > 0", i.e. plain survival without ruin.
    `final_net_worth` may be passed as 1-D `(num_runs,)` (with optional 2-D `net_worth_history`)
    or directly as 2-D `(duration_years, num_runs)`.
    """
    arr = np.asarray(final_net_worth, dtype=float)
    if arr.ndim == 2:
        nw_hist = arr
        final_nw = arr[-1, :]
    else:
        final_nw = arr
        nw_hist = np.asarray(net_worth_history, dtype=float) if net_worth_history is not None else None

    never_depleted = np.all(nw_hist > 0.0, axis=0) if nw_hist is not None else (final_nw > 0.0)
    final_price_level = cumulative_inflation(inflation_matrix)[:, -1]
    target = (success_pct / 100.0) * initial_net_worth * final_price_level
    return never_depleted & (final_nw > target)


def real_final_net_worth(final_net_worth: np.ndarray, inflation_matrix: np.ndarray) -> np.ndarray:
    """Final net worth of each run deflated by that run's own cumulative inflation."""
    return np.asarray(final_net_worth) / cumulative_inflation(inflation_matrix)[:, -1]


def classify_outcome(
    final_net_worth: np.ndarray,
    initial_net_worth: float,
    inflation_matrix: np.ndarray,
    success_pct: float = 0.0,
    net_worth_history: np.ndarray | None = None,
) -> str:
    """TL;DR label for the median run: 'BROKE', 'SHORTFALL', 'DEAD', or 'RICH'.

    - BROKE: median real ending net worth <= 0 (when `net_worth_history` is passed, any path that
      ever depleted to <= 0 is capped at 0 even if post-65 pension inflows later refilled cash).
    - SHORTFALL: median real ending net worth is > 0 but <= (success_pct / 100) * initial_net_worth
      (does not hit the target ending wealth criterion).
    - RICH: median real ending net worth > target and >= RICH_MULTIPLE * initial_net_worth.
    - DEAD: median real ending net worth > target and < RICH_MULTIPLE * initial_net_worth.
    Uses per-run real values rather than mixing a nominal median with a median
    price level, which are generally not from the same run.
    """
    real_final = real_final_net_worth(final_net_worth, inflation_matrix)
    if net_worth_history is not None:
        ever_depleted = np.any(np.asarray(net_worth_history, dtype=float) <= 0.0, axis=0)
        real_final = np.where(ever_depleted, np.minimum(0.0, real_final), real_final)
    med_real = float(np.median(real_final))
    if med_real <= 0:
        return "BROKE"
    target_real = (success_pct / 100.0) * initial_net_worth
    if med_real <= target_real:
        return "SHORTFALL"
    if med_real >= RICH_MULTIPLE * initial_net_worth:
        return "RICH"
    return "DEAD"


def beginning_of_year_withdrawal_rate(history: dict) -> np.ndarray:
    """Net annual portfolio withdrawal (`max(0, expenses + taxes - AHV)`) as % of beginning-of-year net worth.

    Expenses and taxes are the amounts actually paid (`funded_outflows`), so a depleted portfolio
    shows what it paid, not its unpaid target. Uses `initial_net_worth` for Year 0 (falling back to `net_worth[0] + net_outflows[0]`
    if omitted) and `net_worth[t - 1]` for `t >= 1`. Denominators are floored at 1.0 so
    depleted portfolios do not divide by zero.
    """
    nw = np.asarray(history['net_worth'], dtype=float)
    ahv = np.asarray(history.get('income_ahv', 0.0), dtype=float)
    funded_expenses, funded_taxes = funded_outflows(history)
    net_outflows = np.maximum(0.0, funded_expenses + funded_taxes - ahv)

    if 'initial_net_worth' in history:
        y0_nw = np.full((1, nw.shape[1]), float(history['initial_net_worth']), dtype=float)
    else:
        y0_nw = nw[0:1, :] + net_outflows[0:1, :]

    if nw.shape[0] > 1:
        boy_nw = np.vstack([y0_nw, nw[:-1, :]])
    else:
        boy_nw = y0_nw

    start_nw = np.maximum(boy_nw, 1.0)
    return net_outflows / start_nw * 100.0


def _first_true_year(mask: np.ndarray) -> np.ndarray:
    """First 1-based row index where each column of boolean `(duration_years, num_runs)` `mask` is True, or NaN."""
    ever = np.any(mask, axis=0)
    first_idx = np.argmax(mask, axis=0)
    return np.where(ever, first_idx + 1.0, np.nan)


def first_depletion_year(wealth_history: np.ndarray) -> np.ndarray:
    """First 1-based simulation year in which each run's wealth drops to <= 0, or NaN if never.

    Expects `wealth_history` of shape `(duration_years, num_runs)` (e.g. `history['net_worth']`
    or `history['liquid_assets']`).
    """
    return _first_true_year(np.asarray(wealth_history, dtype=float) <= 0.0)


def first_shortfall_year(
    net_worth: np.ndarray,
    initial_net_worth: float,
    inflation_matrix: np.ndarray,
    success_pct: float,
) -> np.ndarray:
    """First 1-based simulation year in which each run's net worth drops to <= target, or NaN if never.

    The target at year `t` is `(success_pct / 100) * initial_net_worth * PriceLevel_{t}`.
    """
    return _first_true_year(_shortfall_matrix(net_worth, initial_net_worth, inflation_matrix, success_pct))


def funded_outflows(history: dict) -> tuple[np.ndarray, np.ndarray]:
    """Living expenses and taxes actually paid each year, shape `(duration_years, num_runs)` each.

    `expenses_paid` / `taxes_paid` hold what was *due*; once a portfolio is depleted the unpaid part
    is recorded in `unfunded_deficit` (and becomes debt). The unpaid amount is attributed to living
    expenses first, then to taxes. When `deficit > expenses`, computing `(expenses + taxes) - deficit`
    directly avoids IEEE-754 cancellation noise where `taxes - (deficit - expenses)` leaves ~1e-12 on
    a completely unfunded run (`deficit == float(expenses + taxes)`).
    """
    expenses = np.asarray(history['expenses_paid'], dtype=float)
    taxes = np.asarray(history.get('taxes_paid', np.zeros_like(expenses)), dtype=float)
    deficit = np.asarray(history.get('unfunded_deficit', np.zeros_like(expenses)), dtype=float)
    funded_expenses = np.maximum(0.0, expenses - deficit)
    funded_taxes = np.where(deficit <= expenses, taxes, np.maximum(0.0, (expenses + taxes) - deficit))
    return funded_expenses, funded_taxes


def effective_tax_rate(history: dict, inflation_matrix: np.ndarray) -> np.ndarray:
    """Lifetime effective tax rate per run: real taxes paid / real total withdrawals (expenses + taxes).

    The share of every franc (euro) taken out of the portfolio that goes to taxes and mandatory
    contributions over the whole horizon. Uses funded outflows (see `funded_outflows`) deflated by
    each run's own price level; 0 for a run that withdrew nothing.
    """
    expenses, taxes = funded_outflows(history)
    price_level = cumulative_inflation(inflation_matrix).T
    real_taxes = np.sum(taxes / price_level, axis=0)
    real_total = np.sum((expenses + taxes) / price_level, axis=0)
    return np.divide(real_taxes, real_total, out=np.zeros_like(real_taxes), where=real_total > 1e-9)


def annual_effective_tax_rate(history: dict) -> np.ndarray:
    """Annual effective tax rate per year and run, in % (0-100), shape `(duration_years, num_runs)`.

    Share of each year's funded withdrawal (`expenses + taxes` actually paid; see `funded_outflows`)
    that goes to taxes and mandatory contributions. 0 where nothing was withdrawn.
    """
    expenses, taxes = funded_outflows(history)
    total = expenses + taxes
    return np.divide(taxes, total, out=np.zeros_like(taxes), where=total > 1e-9) * 100.0


def annual_income_tax_rate(history: dict) -> np.ndarray:
    """Annual average income tax rate per year and run, in %, shape `(duration_years, num_runs)`.

    Divides net income-based taxes (`income_tax` after the DA-1 credit in Switzerland;
    `income_tax + kest` in Austria) by that year's `taxable_income` (`tax_details["taxable_income"]`).
    0 where `taxable_income <= 0`.
    """
    details = history.get("tax_details", {})
    components = history.get("tax_components", {})
    if "taxable_income" in details:
        taxable = np.asarray(details["taxable_income"], dtype=float)
    elif "income_tax" in components:
        taxable = np.zeros_like(components["income_tax"], dtype=float)
    else:
        taxable = np.zeros_like(history["expenses_paid"], dtype=float)
    zeros = np.zeros_like(taxable)
    income_taxes = np.maximum(
        0.0,
        np.asarray(components.get("income_tax", zeros), dtype=float)
        + np.asarray(components.get("kest", zeros), dtype=float),
    )
    return np.divide(income_taxes, taxable, out=np.zeros_like(taxable), where=taxable > 1e-9) * 100.0


def lifetime_real_totals(values: np.ndarray, inflation_matrix: np.ndarray) -> np.ndarray:
    """Sum over the horizon of `values` (shape `(duration_years, num_runs)`) in today's money, per run."""
    return np.sum(np.asarray(values, dtype=float) / cumulative_inflation(inflation_matrix).T, axis=0)


def compute_survival_curves(
    history: dict,
    inflation_matrix: np.ndarray,
    success_pct: float,
) -> dict:
    """Year-by-year survival and target-preservation rates across all runs, in % (0-100).

    - `solvent_pct`: % of runs that have never depleted total net worth (`min_{s <= t} NW_s > 0`).
    - `liquid_solvent_pct`: % of runs that have never depleted liquid assets (`min_{s <= t} Liquid_s > 0`).
    - `above_target_pct`: % of all runs that have never depleted up to `t` and whose net worth
      exceeds `(success_pct / 100) * NW_0 * PriceLevel_{t, i}` at year `t`.
    """
    net_worth = np.asarray(history['net_worth'], dtype=float)
    liquid_assets = np.asarray(history.get('liquid_assets', net_worth), dtype=float)
    initial_nw = float(history['initial_net_worth'])
    cum_inf = cumulative_inflation(inflation_matrix).T

    ever_solvent_nw = np.minimum.accumulate(net_worth, axis=0) > 0.0
    ever_solvent_liq = np.minimum.accumulate(liquid_assets, axis=0) > 0.0
    target_trajectory = (success_pct / 100.0) * initial_nw * cum_inf
    above_target = ever_solvent_nw & (net_worth > target_trajectory)

    return {
        "solvent_pct": np.mean(ever_solvent_nw, axis=1) * 100.0,
        "liquid_solvent_pct": np.mean(ever_solvent_liq, axis=1) * 100.0,
        "above_target_pct": np.mean(above_target, axis=1) * 100.0,
    }


def _summarize_timing(
    mask: np.ndarray, years: np.ndarray, ages: np.ndarray
) -> tuple[float | None, int | None, float | None, float | None]:
    if not np.any(mask):
        return None, None, None, None
    return (
        float(np.nanmin(ages)),
        int(np.nanmin(years)),
        float(np.nanmedian(ages)),
        float(np.nanmedian(years)),
    )


def summarize_failure_timing(
    history: dict,
    inflation_matrix: np.ndarray,
    success_pct: float,
    start_age: int,
) -> dict:
    """Decomposes simulation failures by severity (depletion vs target shortfall) and timing."""
    net_worth = np.asarray(history['net_worth'], dtype=float)
    liquid_assets = np.asarray(history.get('liquid_assets', net_worth), dtype=float)
    final_nw = net_worth[-1, :]
    initial_nw = float(history['initial_net_worth'])

    success_mask = compute_success_mask(final_nw, initial_nw, inflation_matrix, success_pct, net_worth_history=net_worth)
    depletion_years = first_depletion_year(net_worth)
    liquid_depletion_years = first_depletion_year(liquid_assets)
    shortfall_years = first_shortfall_year(net_worth, initial_nw, inflation_matrix, success_pct)

    # 1-based year `yr` corresponds to retirement year `idx = yr - 1` lived at `start_age + yr - 1`.
    depletion_ages = start_age + depletion_years - 1.0
    liquid_depletion_ages = start_age + liquid_depletion_years - 1.0
    shortfall_ages = start_age + shortfall_years - 1.0

    depleted_mask = ~np.isnan(depletion_years)
    liquid_depleted_mask = ~np.isnan(liquid_depletion_years)
    ever_shortfall_mask = ~np.isnan(shortfall_years)
    pre_65_liquid_mask = liquid_depleted_mask & (liquid_depletion_ages < 65)
    shortfall_mask = (~success_mask) & (~depleted_mask)

    earliest_age, earliest_year, median_age, median_year = _summarize_timing(
        depleted_mask, depletion_years, depletion_ages
    )
    earliest_sf_age, earliest_sf_year, median_sf_age, median_sf_year = _summarize_timing(
        ever_shortfall_mask, shortfall_years, shortfall_ages
    )

    return {
        "depletion_years": depletion_years,
        "liquid_depletion_years": liquid_depletion_years,
        "shortfall_years": shortfall_years,
        "depletion_rate_pct": float(np.mean(depleted_mask) * 100.0),
        "pre_65_depletion_rate_pct": float(np.mean(pre_65_liquid_mask) * 100.0),
        "shortfall_rate_pct": float(np.mean(shortfall_mask) * 100.0),
        "shortfall_occurrence_rate_pct": float(np.mean(ever_shortfall_mask) * 100.0),
        "earliest_depletion_age": earliest_age,
        "earliest_depletion_year": earliest_year,
        "median_depletion_age": median_age,
        "median_depletion_year": median_year,
        "earliest_shortfall_age": earliest_sf_age,
        "earliest_shortfall_year": earliest_sf_year,
        "median_shortfall_age": median_sf_age,
        "median_shortfall_year": median_sf_year,
    }


def format_depletion_label(
    run_idx: int,
    depletion_years: np.ndarray,
    liquid_depletion_years: np.ndarray,
    start_age: int,
) -> str:
    """Human-readable depletion age/year label for a single cohort or run."""
    dep_yr = depletion_years[run_idx]
    if not np.isnan(dep_yr):
        yr = int(dep_yr)
        return f"Age {start_age + yr - 1} (Yr {yr})"
    liq_yr = liquid_depletion_years[run_idx]
    if not np.isnan(liq_yr):
        yr = int(liq_yr)
        return f"Liq Age {start_age + yr - 1} (Yr {yr})"
    return "Survived"


def format_shortfall_label(
    run_idx: int,
    shortfall_years: np.ndarray,
    start_age: int,
) -> str:
    """Human-readable shortfall age/year label ('Age X (Yr Y)' or 'Never')."""
    sf_yr = shortfall_years[run_idx]
    if not np.isnan(sf_yr):
        yr = int(sf_yr)
        return f"Age {start_age + yr - 1} (Yr {yr})"
    return "Never"


def _shortfall_matrix(
    net_worth: np.ndarray,
    initial_net_worth: float,
    inflation_matrix: np.ndarray,
    success_pct: float,
) -> np.ndarray:
    """Boolean `(duration_years, num_runs)` mask of years with NW <= success target."""
    nw = np.asarray(net_worth, dtype=float)
    target = (success_pct / 100.0) * float(initial_net_worth) * cumulative_inflation(inflation_matrix).T
    return nw <= target


def years_in_shortfall(
    net_worth: np.ndarray,
    initial_net_worth: float,
    inflation_matrix: np.ndarray,
    success_pct: float,
) -> np.ndarray:
    """Number of simulation years each run spent at or below the success target (not necessarily contiguous)."""
    return np.sum(_shortfall_matrix(net_worth, initial_net_worth, inflation_matrix, success_pct), axis=0)


def min_real_net_worth(net_worth: np.ndarray, inflation_matrix: np.ndarray) -> np.ndarray:
    """Lowest real (deflated by each run's own price level) year-end net worth reached per run."""
    return np.min(np.asarray(net_worth, dtype=float) / cumulative_inflation(inflation_matrix).T, axis=0)


# Severity groups used by `worst_path_order`, most severe first.
OUTCOME_DEPLETED = "Depleted"
OUTCOME_FAILED = "Failed"
OUTCOME_RECOVERED = "Recovered"
OUTCOME_NEVER_BREACHED = "Never breached"


def classify_path_outcomes(
    history: dict,
    inflation_matrix: np.ndarray,
    success_pct: float,
) -> np.ndarray:
    """Severity label per run.

    - `Depleted`: total net worth reached <= 0 at some point.
    - `Failed`: never depleted, but final real net worth is at or below the success target.
    - `Recovered`: breached the success target during retirement but finished above it.
    - `Never breached`: stayed strictly above the success target every year.
    """
    net_worth = np.asarray(history['net_worth'], dtype=float)
    initial_nw = float(history['initial_net_worth'])
    depleted = ~np.isnan(first_depletion_year(net_worth))
    success = compute_success_mask(net_worth[-1, :], initial_nw, inflation_matrix, success_pct, net_worth_history=net_worth)
    ever_shortfall = np.any(_shortfall_matrix(net_worth, initial_nw, inflation_matrix, success_pct), axis=0)
    return np.select(
        [depleted, ~success, ever_shortfall],
        [OUTCOME_DEPLETED, OUTCOME_FAILED, OUTCOME_RECOVERED],
        default=OUTCOME_NEVER_BREACHED,
    )


def worst_path_order(
    history: dict,
    inflation_matrix: np.ndarray,
    success_pct: float,
    outcomes: np.ndarray | None = None,
) -> np.ndarray:
    """Run indices ordered from worst to best by outcome severity.

    1. Depleted: earliest depletion year first.
    2. Failed: lowest final real net worth first.
    3. Recovered: most years spent in shortfall first.
    4. Never breached: lowest final real net worth first.

    Remaining ties are broken by lowest final real net worth.
    """
    net_worth = np.asarray(history['net_worth'], dtype=float)
    initial_nw = float(history['initial_net_worth'])
    if outcomes is None:
        outcomes = classify_path_outcomes(history, inflation_matrix, success_pct)
    group = np.select(
        [outcomes == OUTCOME_DEPLETED, outcomes == OUTCOME_FAILED, outcomes == OUTCOME_RECOVERED],
        [0, 1, 2],
        default=3,
    )
    final_real = real_final_net_worth(net_worth[-1, :], inflation_matrix)
    depletion_year = first_depletion_year(net_worth)
    yrs_sf = years_in_shortfall(net_worth, initial_nw, inflation_matrix, success_pct)
    within_group = np.select(
        [group == 0, group == 1, group == 2],
        [np.nan_to_num(depletion_year, nan=np.inf), final_real, -yrs_sf.astype(float)],
        default=final_real,
    )
    return np.lexsort((final_real, within_group, group))


def representative_path_indices(
    history: dict,
    inflation_matrix: np.ndarray,
    success_pct: float,
    outcomes: np.ndarray | None = None,
    ranked_paths: np.ndarray | None = None,
) -> dict[str, int]:
    """Concrete run indices for the Worst, P10, P50, P90, and Best outcomes.

    - `worst`: first path in `worst_path_order` (severity-ranked).
    - `p10`, `p50`, `p90`, `best`: quantile positions of `real_final_net_worth`.
    """
    net_worth = np.asarray(history["net_worth"], dtype=float)
    n = net_worth.shape[1]
    if ranked_paths is None:
        ranked_paths = worst_path_order(history, inflation_matrix, success_pct, outcomes=outcomes)
    real_final = real_final_net_worth(net_worth[-1, :], inflation_matrix)
    order = np.argsort(real_final, kind="stable")
    return {
        "worst": int(ranked_paths[0]),
        "p10": int(order[int(round(0.10 * (n - 1)))]),
        "p50": int(order[int(round(0.50 * (n - 1)))]),
        "p90": int(order[int(round(0.90 * (n - 1)))]),
        "best": int(order[-1]),
    }


def path_year_statement(
    history: dict,
    inflation_matrix: np.ndarray,
    run_idx: int,
    start_age: int,
    *,
    real: bool = True,
    start_calendar_year: int | None = None,
) -> dict[str, np.ndarray]:
    """Per-year financial statement arrays for a single simulation run `run_idx`.

    When `real=True`, all monetary amounts are deflated by that run's own realized CPI
    (with `start_nw[t]` deflated by year `t - 1`'s CPI so `start_nw[t] == end_nw[t - 1]`).
    Returns a dict of 1-D arrays of length `duration_years`.
    """
    nw_all = np.asarray(history["net_worth"], dtype=float)
    duration_years = nw_all.shape[0]
    inf_row = np.asarray(inflation_matrix, dtype=float)[run_idx, :]
    cum_inf = cumulative_inflation(inflation_matrix)[run_idx, :]
    deflator = cum_inf if real else np.ones(duration_years, dtype=float)

    initial_nw = float(history["initial_net_worth"])
    end_nw_nom = nw_all[:, run_idx]
    end_nw = end_nw_nom / deflator
    start_nw = np.empty(duration_years, dtype=float)
    start_nw[0] = initial_nw
    if duration_years > 1:
        start_nw[1:] = end_nw[:-1]

    funded_exp_all, funded_tax_all = funded_outflows(history)
    expenses = funded_exp_all[:, run_idx] / deflator
    taxes = funded_tax_all[:, run_idx] / deflator
    unfunded = np.asarray(history.get("unfunded_deficit", np.zeros_like(nw_all)), dtype=float)[:, run_idx] / deflator
    dividends = np.asarray(history.get("income_dividends", np.zeros_like(nw_all)), dtype=float)[:, run_idx] / deflator
    interest = np.asarray(history.get("income_interest", np.zeros_like(nw_all)), dtype=float)[:, run_idx] / deflator
    pension = np.asarray(history.get("income_ahv", np.zeros_like(nw_all)), dtype=float)[:, run_idx] / deflator
    fees = np.asarray(history.get("fees_paid", np.zeros_like(nw_all)), dtype=float)[:, run_idx] / deflator
    liquid = np.asarray(history.get("liquid_assets", nw_all), dtype=float)[:, run_idx] / deflator
    p2 = np.asarray(history.get("pillar_2", np.zeros_like(nw_all)), dtype=float)[:, run_idx] / deflator
    p3a = np.asarray(history.get("pillar_3a", np.zeros_like(nw_all)), dtype=float)[:, run_idx] / deflator
    pensions_locked = p2 + p3a

    wr = beginning_of_year_withdrawal_rate(history)[:, run_idx].copy()
    # Mask years starting insolvent/depleted (boy_nw <= 0): dividing by the 1.0 floor would show
    # meaningless multi-million-% rates when Pillar 2/3a capital withdrawal taxes are paid at source.
    wr[start_nw <= 0.0] = np.nan
    eff_tr = annual_effective_tax_rate(history)[:, run_idx]
    below_wm = np.asarray(history.get("below_watermark", np.zeros_like(nw_all, dtype=bool)), dtype=bool)[:, run_idx]
    depleted = end_nw_nom <= 0.0
    status = np.where(depleted, "Depleted", np.where(below_wm, "Below Watermark", "OK"))

    years = (
        np.arange(start_calendar_year, start_calendar_year + duration_years)
        if start_calendar_year is not None
        else np.arange(1, duration_years + 1)
    )
    out: dict[str, np.ndarray] = {
        "age": np.arange(start_age, start_age + duration_years),
        "year": years,
        "inflation_pct": inf_row * 100.0,
        "start_nw": start_nw,
        "dividends": dividends,
        "interest": interest,
        "pension": pension,
        "expenses": expenses,
        "taxes": taxes,
        "unfunded_deficit": unfunded,
        "fees": fees,
        "liquid_end": liquid,
        "pensions_end": pensions_locked,
        "end_nw": end_nw,
        "withdrawal_rate_pct": wr,
        "effective_tax_rate_pct": eff_tr,
        "status": status,
    }
    components = history.get("tax_components", {})
    comp_sum_nom = np.zeros(duration_years, dtype=float)
    for name, vals in components.items():
        col = np.asarray(vals, dtype=float)[:, run_idx]
        comp_sum_nom += col
        out[f"tax_{name}"] = col / deflator
    if components:
        cap_wd = np.maximum(0.0, np.asarray(history["taxes_paid"], dtype=float)[:, run_idx] - comp_sum_nom)
        out["tax_capital_withdrawal_tax"] = cap_wd / deflator
    return out

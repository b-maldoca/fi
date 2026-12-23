from functools import lru_cache

import numpy as np

# Canton Zurich cantonal multiplier (Staatssteuerfuss) for 2026 and the City of
# Zurich municipal multiplier (Gemeindesteuerfuss). These are political, not
# inflation-linked, parameters. They are the defaults for every tariff below and
# for `SimConfig`, so programmatic callers get realistic Zurich City taxes unless
# they deliberately override them.
ZURICH_CANTONAL_MULTIPLIER = 0.95
ZURICH_CITY_MUNICIPAL_MULTIPLIER = 1.19

# Base-year tariffs are for tax year 2026 (single, no children). They were
# reverse-engineered from, and are verified against, the official ESTV tax
# calculator (swisstaxcalculator.estv.admin.ch) for Zurich City; see
# tests/test_tax_engine.py::test_*_matches_estv_2026. The simulation indexes the
# bracket edges forward to CPI every year (Art. 39 DBG / § 48 StG ZH).
#
# Deliberate simplifications (all < CHF 25/year, and they would break the
# positive homogeneity that bracket indexation relies on): taxable amounts are not
# rounded down to CHF 100 / CHF 1,000, federal tax below CHF 25 is not waived
# (Art. 36 Abs. 3 DBG), and the CHF 24 Zurich personal tax is not modelled.

# Federal Income Tax Brackets (2026, Art. 36 Abs. 1 DBG, single)
# Format: (Threshold, Rate)
FEDERAL_INCOME_BRACKETS = [
    (0, 0.0000),
    (15_200, 0.0077),
    (33_200, 0.0088),
    (43_500, 0.0264),
    (58_000, 0.0297),
    (76_200, 0.0594),
    (82_100, 0.0660),
    (108_900, 0.0880),
    (141_500, 0.1100),
    (185_100, 0.1320),
]

# Art. 128 BV / Art. 36 DBG: the federal income tax never exceeds 11.5% of
# taxable income. Once the tariff's average rate reaches 11.5% (at about CHF 794,000
# in 2026) the tax is a flat 11.5% of the *whole* income, i.e. tax = min(tariff(x), 0.115 * x).
FEDERAL_MAX_AVERAGE_RATE = 0.115

# Art. 38 DBG: lump-sum pension withdrawals are taxed at 1/5 of the Art. 36 tariff.
FEDERAL_CAPITAL_WITHDRAWAL_FRACTION = 1.0 / 5.0

# § 37 StG ZH (since tax period 2022): the rate is the one that would apply if an
# annual pension of 1/20 of the lump sum were paid instead, and the simple state
# tax is at least 2% of the lump sum.
ZURICH_CAPITAL_WITHDRAWAL_RATE_DIVISOR = 20.0
ZURICH_CAPITAL_WITHDRAWAL_MIN_SIMPLE_RATE = 0.02

# Zurich Cantonal Income Tax Brackets (2026, § 35 Abs. 1 StG ZH Grundtarif, BASE RATE)
# Note: Base rate must be multiplied by the combined multiplier (Steuerfuss).
ZURICH_INCOME_BRACKETS = [
    (0, 0.00),
    (7_000, 0.02),
    (12_000, 0.03),
    (16_800, 0.04),
    (24_800, 0.05),
    (34_500, 0.06),
    (45_700, 0.07),
    (58_800, 0.08),
    (76_400, 0.09),
    (110_400, 0.10),
    (144_100, 0.11),
    (197_400, 0.12),
    (266_700, 0.13),
]

# Zurich Cantonal Wealth Tax Brackets (2026, § 47 Abs. 1 StG ZH, single, BASE RATE)
ZURICH_WEALTH_BRACKETS = [
    (0, 0.0000),
    (81_000, 0.0005),
    (322_000, 0.0010),
    (726_000, 0.0015),
    (1_371_000, 0.0020),
    (2_339_000, 0.0025),
    (3_304_000, 0.0030),
]

# SVA Zürich administrative fee surcharge (Verwaltungskostenbeitrag) for non-gainfully
# employed persons: 5% on top of the statutory AHV/IV/EO contributions
# (statutory cap under Art. 157 AHVV). Deductible from taxable income alongside the
# base contribution (Art. 33 Abs. 1 lit. d DBG / § 31 Abs. 1 lit. d StG ZH).
AHV_ADMIN_FEE_RATE = 0.05

# Art. 28 Abs. 1 AHVV (AS 2026 541, effective 1 January 2027) / Merkblatt 2.03 (2027):
# Annual AHV/IV/EO base contributions for non-employed persons (excl. admin surcharge).
AHV_NON_WORKER_MIN_BASE = 541.0
AHV_NON_WORKER_MAX_BASE = 27_050.0

# Art. 39–40 AHVG / Art. 55ter & 56 AHVV (AHV 21 / Merkblatt 3.04):
# Flexible AHV claiming window (63–70, reference age 65). Early claiming (Art. 40 AHVG /
# Art. 56 AHVV) reduces the lifelong pension by 6.8% per year; deferral (Art. 39 AHVG /
# Art. 55ter AHVV) increases it by the statutory supplement.
AHV_MIN_CLAIMING_AGE = 63
AHV_MAX_CLAIMING_AGE = 70
AHV_CLAIMING_FACTORS: dict[int, float] = {
    63: 0.864,  # -13.6% (2 years early)
    64: 0.932,  # -6.8% (1 year early)
    65: 1.000,  # Reference age
    66: 1.052,  # +5.2% (1 year deferred)
    67: 1.108,  # +10.8% (2 years deferred)
    68: 1.171,  # +17.1% (3 years deferred)
    69: 1.240,  # +24.0% (4 years deferred)
    70: 1.315,  # +31.5% (5 years deferred)
}


def ahv_claiming_factor(claiming_age: int) -> float:
    """Statutory AHV pension multiplier for claiming at `claiming_age` (63–70, reference age 65)."""
    if isinstance(claiming_age, bool) or not isinstance(claiming_age, (int, np.integer)):
        raise ValueError(f"ahv_claiming_age ({claiming_age!r}) must be an integer.")
    age = int(claiming_age)
    if age not in AHV_CLAIMING_FACTORS:
        raise ValueError(
            f"ahv_claiming_age ({age}) must be between {AHV_MIN_CLAIMING_AGE} and {AHV_MAX_CLAIMING_AGE}."
        )
    return AHV_CLAIMING_FACTORS[age]


# US withholding tax on dividends paid to a Swiss resident who filed a W-8BEN: the treaty rate
# of the CH-US double taxation agreement (Art. 10 Abs. 2 lit. b DBA CH-US) instead of 30%.
US_DIVIDEND_WITHHOLDING_RATE = 0.15

# Verordnung über die Anrechnung ausländischer Quellensteuern (SR 672.201): the residual foreign
# withholding tax is credited against Swiss income tax (form DA-1 in Zurich) only if the creditable
# foreign taxes of the year add up to at least CHF 100. Below that threshold no credit is granted
# and the foreign income is taxed net of the withholding tax. A fixed nominal amount (not indexed).
FOREIGN_TAX_CREDIT_MIN_CLAIM = 100.0


def _is_scalar(x) -> bool:
    return np.isscalar(x) or (isinstance(x, np.ndarray) and x.ndim == 0)


def _as_output(result: np.ndarray, is_scalar: bool):
    """Returns a Python float for scalar inputs and the array otherwise."""
    return float(result) if is_scalar else result


@lru_cache(maxsize=32)
def _compiled_brackets(brackets: tuple[tuple[float, float], ...]) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Precomputes bracket edges and cumulative tax at each edge for O(log K) `np.interp` evaluation."""
    edges = np.array([float(t) for t, _ in brackets], dtype=float)
    rates = np.array([float(r) for _, r in brackets], dtype=float)
    cum = np.zeros_like(edges)
    if edges.size > 1:
        cum[1:] = np.cumsum(np.diff(edges) * rates[:-1])
    return edges, cum, float(edges[-1]), float(rates[-1])


def _calculate_bracket_tax(taxable_amount: np.ndarray, brackets: list) -> np.ndarray:
    """Vectorized calculation of progressive tax brackets (negative inputs clamp to 0)."""
    arr = np.maximum(0.0, np.asarray(taxable_amount, dtype=float))
    if not brackets:
        return np.zeros_like(arr, dtype=float)
    edges, cum, top_edge, top_rate = _compiled_brackets(tuple(brackets))
    tax = np.interp(arr, edges, cum)
    if top_rate != 0.0:
        tax = tax + np.maximum(0.0, arr - top_edge) * top_rate
    return np.asarray(tax, dtype=float)


def _federal_income_tariff(taxable_income: np.ndarray) -> np.ndarray:
    """Art. 36 DBG tariff for singles, including the 11.5% flat-rate ceiling."""
    arr = np.maximum(0.0, np.asarray(taxable_income, dtype=float))
    return np.minimum(_calculate_bracket_tax(arr, FEDERAL_INCOME_BRACKETS), FEDERAL_MAX_AVERAGE_RATE * arr)


def calculate_income_tax(
    taxable_income: np.ndarray,
    cantonal_multiplier: float = ZURICH_CANTONAL_MULTIPLIER,
    municipal_multiplier: float = ZURICH_CITY_MUNICIPAL_MULTIPLIER,
) -> np.ndarray:
    """
    Calculate combined Federal, Cantonal, and Municipal income tax.

    The Zurich base tariff is scaled by the sum of the cantonal and municipal
    multipliers (Steuerfuss). The defaults are the Canton Zurich 2026 cantonal
    multiplier of 0.95 plus the City of Zurich municipal multiplier of 1.19,
    i.e. a total multiplier of 2.14.
    """
    fed_tax = _federal_income_tariff(taxable_income)
    cantonal_base_tax = _calculate_bracket_tax(taxable_income, ZURICH_INCOME_BRACKETS)
    result = fed_tax + cantonal_base_tax * (cantonal_multiplier + municipal_multiplier)
    return _as_output(result, _is_scalar(taxable_income))


def calculate_foreign_tax_credit(
    foreign_tax: np.ndarray,
    foreign_income: np.ndarray,
    income_tax: np.ndarray,
    taxable_income: np.ndarray,
) -> np.ndarray:
    """
    Credit for residual foreign withholding tax (Anrechnung ausländischer Quellensteuern, SR 672.201).

    Ordinary credit: the foreign tax is credited up to the Swiss income tax attributable to the
    foreign income (the "Maximalbetrag"), i.e. the foreign income times the average Swiss rate
    (federal + cantonal + municipal; church tax is excluded and not modelled here):

        credit = min(foreign_tax, min(foreign_income, taxable_income) * income_tax / taxable_income)

    The foreign income counts at most up to the taxable income: when general deductions (e.g. the
    AHV non-worker contributions) push the taxable income below the foreign income, the whole Swiss
    income tax is attributable to it, and the credit never exceeds the Swiss income tax.
    The law computes the maximum separately for the federal and the cantonal/municipal tax; the
    total is the same. `foreign_income` is the gross income (the model has no deductible asset
    management costs). The CHF 100 minimum claim (`FOREIGN_TAX_CREDIT_MIN_CLAIM`) is applied by the
    caller, because below it the income is also declared net of the foreign tax.
    """
    is_scalar = all(_is_scalar(x) for x in (foreign_tax, foreign_income, income_tax, taxable_income))
    foreign_tax, foreign_income, income_tax, taxable_income = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (foreign_tax, foreign_income, income_tax, taxable_income))
    )
    average_rate = np.divide(
        income_tax, taxable_income, out=np.zeros_like(income_tax), where=taxable_income > 0.0
    )
    maximum = np.clip(foreign_income, 0.0, np.maximum(0.0, taxable_income)) * average_rate
    credit = np.clip(np.minimum(foreign_tax, maximum), 0.0, np.maximum(0.0, income_tax))
    return _as_output(credit, is_scalar)


def calculate_wealth_tax(
    taxable_wealth: np.ndarray,
    cantonal_multiplier: float = ZURICH_CANTONAL_MULTIPLIER,
    municipal_multiplier: float = ZURICH_CITY_MUNICIPAL_MULTIPLIER,
) -> np.ndarray:
    """
    Calculate Cantonal and Municipal wealth tax. (Federal level does not have a wealth tax).
    """
    cantonal_base_tax = _calculate_bracket_tax(taxable_wealth, ZURICH_WEALTH_BRACKETS)
    result = cantonal_base_tax * (cantonal_multiplier + municipal_multiplier)
    return _as_output(result, _is_scalar(taxable_wealth))


def calculate_capital_withdrawal_tax(
    amount: np.ndarray,
    cantonal_multiplier: float = ZURICH_CANTONAL_MULTIPLIER,
    municipal_multiplier: float = ZURICH_CITY_MUNICIPAL_MULTIPLIER,
) -> np.ndarray:
    """
    Calculate the separate tax on lump-sum withdrawals from Pillar 2 and Pillar 3a.

    Federal (Art. 38 DBG): 1/5 of the ordinary Art. 36 tariff applied to the
    whole amount (so the effective federal rate is capped at 11.5% / 5 = 2.3%).

    Zurich (§ 37 StG ZH, since 2022): the simple state tax is levied at the rate
    that the ordinary income tariff would apply to an annual pension of 1/20 of
    the lump sum, applied to the whole lump sum, and is at least 2% of it:

        simple_tax = max(0.02 * C, 20 * T_ZH(C / 20))

    It is then multiplied by the cantonal + municipal Steuerfuss. Both parts are
    positively homogeneous of degree 1 in (amount, bracket edges), so the
    bracket-indexation identity used by the simulation engine still holds.
    """
    arr = np.maximum(0.0, np.asarray(amount, dtype=float))
    fed_tax = _federal_income_tariff(arr) * FEDERAL_CAPITAL_WITHDRAWAL_FRACTION

    divisor = ZURICH_CAPITAL_WITHDRAWAL_RATE_DIVISOR
    rate_based_simple_tax = divisor * _calculate_bracket_tax(arr / divisor, ZURICH_INCOME_BRACKETS)
    simple_tax = np.maximum(ZURICH_CAPITAL_WITHDRAWAL_MIN_SIMPLE_RATE * arr, rate_based_simple_tax)

    result = fed_tax + simple_tax * (cantonal_multiplier + municipal_multiplier)
    return _as_output(result, _is_scalar(amount))


def calculate_ahv_non_worker(
    wealth: np.ndarray,
    imputed_pension_income: np.ndarray = 0,
    admin_fee_rate: float = AHV_ADMIN_FEE_RATE,
) -> np.ndarray:
    """
    Calculate AHV/IV/EO mandatory contributions for non-working early retirees,
    including the SVA Zürich administrative surcharge (Verwaltungskostenbeitrag).

    Based on wealth and 20x annual pension income (Art. 28 Abs. 1 AHVV, AS 2026 541,
    effective 1 January 2027 / Merkblatt 2.03): base min 541 CHF (< 360k), 657.20 CHF
    at 360k + 106 CHF per 50k step up to 1.76M (3,625.20 CHF), then + 159 CHF per 50k
    step up to base max 27,050 CHF (at 9.16M+). With the default 5% SVA Zürich admin
    surcharge: min 568.05 CHF, max 28,402.50 CHF.
    """
    is_scalar = _is_scalar(wealth) and _is_scalar(imputed_pension_income)

    wealth_arr = np.maximum(0.0, np.asarray(wealth, dtype=float))
    imputed_arr = np.maximum(0.0, np.asarray(imputed_pension_income, dtype=float))

    determining_wealth = wealth_arr + (20 * imputed_arr)
    # Guard against 1-ULP IEEE-754 underflow in `(x / f) // 50_000` under bracket indexation
    # (e.g. `360_000 * f / f == 359_999.99999999994`), without shifting integer CHF inputs.
    w_scaled = determining_wealth * (1.0 + 1e-12)

    # 657.20 CHF at 360k + 106 CHF per 50k step up to 1.76M (step 28 -> 3,625.20 CHF)
    steps_mid = np.maximum(0.0, (w_scaled - 360_000) // 50_000)
    contrib_mid = 657.20 + steps_mid * 106.0

    # 3,625.20 CHF at 1.76M + 159 CHF per 50k step above 1.76M (capped at 27,050 CHF at 9.16M)
    steps_high = np.maximum(0.0, (w_scaled - 1_760_000) // 50_000)
    contrib_high = 3_625.20 + steps_high * 159.0

    # Combine based on thresholds
    contribution = np.where(
        w_scaled < 360_000,
        AHV_NON_WORKER_MIN_BASE,
        np.where(w_scaled < 1_760_000, contrib_mid, contrib_high),
    )

    # Cap at max limit (27,050 CHF base), then apply administrative surcharge (default 5%)
    total = np.minimum(contribution, AHV_NON_WORKER_MAX_BASE) * (1.0 + admin_fee_rate)
    return _as_output(total, is_scalar)

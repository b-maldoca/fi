"""Unit tests for inflation-indexed Swiss tax brackets and AHV step scaling."""

import numpy as np
import pytest

from src.simulation_engine import run_simulation
from src.tax_engine import calculate_ahv_non_worker, calculate_income_tax, calculate_wealth_tax
from tests.helpers import make_config


def _indexation_config(bracket_indexation: float, inflation_mean: float = 0.04, duration_years: int = 10, **overrides):
    defaults = dict(
        duration_years=duration_years,
        inflation_mean=inflation_mean,
        start_age=45,
        dividend_yield=0.02,
        enable_smart_selling=False,
        initial_liquid_wealth=3_000_000.0,
        alloc_non_us_stocks=0.6,
        alloc_chf_cash=0.4,
        rebalance_strategy="Yearly",
        annual_base_expenses=60_000.0,
        bracket_indexation=bracket_indexation,
    )
    return make_config(**(defaults | overrides))


def test_bracket_indexation_matches_homogeneity_identity():
    """Full indexation equals T_indexed(x, f) == f * T_nominal(x / f)."""
    duration_years, inflation = 8, 0.04
    cfg = _indexation_config(1.0, inflation_mean=inflation, duration_years=duration_years)
    history = run_simulation(cfg, np.zeros((1, duration_years * 12, 5)), np.full((1, duration_years), inflation))

    year = duration_years - 1
    f = (1.0 + inflation) ** duration_years
    assets = history["liquid_assets_by_class"][year, 0, :]
    expenses = float(history["expenses_paid"][year, 0])
    taxes = float(history["taxes_paid"][year, 0])

    total_liquid_end = float(np.sum(assets)) + expenses + taxes
    equities = float(assets[1]) + (taxes + expenses) * (float(assets[1]) / float(np.sum(assets)))
    taxable_wealth = max(0.0, total_liquid_end - expenses)
    ahv_contrib = f * float(calculate_ahv_non_worker(taxable_wealth / f))
    taxable_income = max(0.0, equities * cfg.dividend_yield - ahv_contrib)

    expected = (
        f * float(calculate_income_tax(taxable_income / f, cfg.cantonal_multiplier, cfg.municipal_multiplier))
        + f * float(calculate_wealth_tax(taxable_wealth / f, cfg.cantonal_multiplier, cfg.municipal_multiplier))
        + ahv_contrib
    )
    assert taxes == pytest.approx(expected, rel=1e-6)

    unindexed_ahv = float(calculate_ahv_non_worker(taxable_wealth))
    unindexed = (
        float(calculate_income_tax(max(0.0, equities * cfg.dividend_yield - unindexed_ahv), cfg.cantonal_multiplier, cfg.municipal_multiplier))
        + float(calculate_wealth_tax(taxable_wealth, cfg.cantonal_multiplier, cfg.municipal_multiplier))
        + unindexed_ahv
    )
    assert unindexed > expected


def test_bracket_indexation_is_noop_without_inflation():
    duration_years = 6
    ret = np.zeros((1, duration_years * 12, 5))
    inf = np.zeros((1, duration_years))
    frozen = run_simulation(_indexation_config(0.0, inflation_mean=0.0, duration_years=duration_years), ret, inf)
    indexed = run_simulation(_indexation_config(1.0, inflation_mean=0.0, duration_years=duration_years), ret, inf)
    np.testing.assert_allclose(frozen["taxes_paid"], indexed["taxes_paid"])
    np.testing.assert_allclose(frozen["net_worth"], indexed["net_worth"])


def test_bracket_indexation_monotonic_between_extremes():
    duration_years, inflation = 12, 0.04
    ret = np.zeros((1, duration_years * 12, 5))
    inf = np.full((1, duration_years), inflation)

    histories = {
        p: run_simulation(_indexation_config(p, inflation_mean=inflation, duration_years=duration_years), ret, inf)
        for p in (0.0, 0.5, 1.0)
    }
    totals = {p: float(np.sum(h["taxes_paid"][:, 0])) for p, h in histories.items()}
    assert totals[0.0] > totals[0.5] > totals[1.0]

    gap_year_0 = float(histories[0.0]["taxes_paid"][0, 0] / histories[1.0]["taxes_paid"][0, 0])
    gap_final = float(histories[0.0]["taxes_paid"][-1, 0] / histories[1.0]["taxes_paid"][-1, 0])
    assert gap_final > gap_year_0 > 1.0


def test_bracket_indexation_scales_ahv_step_function():
    duration_years, inflation = 5, 0.10
    ret = np.zeros((1, duration_years * 12, 5))
    inf = np.full((1, duration_years), inflation)
    common = dict(
        inflation_mean=inflation,
        duration_years=duration_years,
        start_age=50,
        initial_liquid_wealth=1.0,
        annual_base_expenses=0.0,
        dividend_yield=0.0,
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
    )
    frozen = run_simulation(_indexation_config(0.0, **common), ret, inf)
    indexed = run_simulation(_indexation_config(1.0, **common), ret, inf)

    for year in range(duration_years):
        f = (1.0 + inflation) ** (year + 1)
        assert frozen["taxes_paid"][year, 0] == pytest.approx(568.05)
        assert indexed["taxes_paid"][year, 0] == pytest.approx(568.05 * f)

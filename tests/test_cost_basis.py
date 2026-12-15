"""Unit tests for average-cost basis helpers and realized/unrealized gain tracking."""

import numpy as np
import pytest

from src.simulation_engine import (
    NON_CASH_ASSETS,
    SimConfig,
    _buy,
    _rebalance_to,
    _sell,
    run_simulation,
)
from tests.helpers import make_config


def _config(**overrides) -> SimConfig:
    defaults = dict(
        start_age=66,
        initial_liquid_wealth=1_000_000.0,
        annual_base_expenses=50_000.0,
        rebalance_strategy="Never",
        enable_smart_selling=False,
    )
    return make_config(**(defaults | overrides))


# --- helpers -----------------------------------------------------------------


def test_sell_uses_average_cost():
    assets = np.array([[200.0, 50.0, 10.0, 0.0, 0.0]])
    basis = np.array([[100.0, 50.0, 10.0, 0.0, 0.0]])
    realized = _sell(assets, basis, np.array([[50.0, 10.0, 0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(realized, [[25.0, 0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(assets, [[150.0, 40.0, 10.0, 0.0, 0.0]])
    np.testing.assert_allclose(basis, [[75.0, 40.0, 10.0, 0.0, 0.0]])
    assert basis[0, 0] / assets[0, 0] == pytest.approx(0.5)


def test_sell_realizes_losses():
    assets = np.array([[80.0, 0.0, 0.0, 0.0, 0.0]])
    basis = np.array([[100.0, 0.0, 0.0, 0.0, 0.0]])
    realized = _sell(assets, basis, np.array([[40.0, 0.0, 0.0, 0.0, 0.0]]))
    assert realized[0, 0] == pytest.approx(-10.0)
    assert basis[0, 0] == pytest.approx(50.0)


def test_buy_adds_purchase_price_to_basis():
    assets = np.array([[100.0, 0.0, 0.0, 0.0, 0.0]])
    basis = np.array([[60.0, 0.0, 0.0, 0.0, 0.0]])
    _buy(assets, basis, np.array([[40.0, 10.0, 0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(assets, [[140.0, 10.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(basis, [[100.0, 10.0, 0.0, 0.0, 0.0]])


def test_rebalance_books_sells_and_buys_only_for_masked_runs():
    assets = np.array([[150.0, 0.0, 50.0, 0.0, 0.0], [150.0, 0.0, 50.0, 0.0, 0.0]])
    basis = np.array([[75.0, 0.0, 50.0, 0.0, 0.0], [75.0, 0.0, 50.0, 0.0, 0.0]])
    mask = np.array([True, False])
    target = np.array([[100.0, 0.0, 100.0, 0.0, 0.0]])

    realized = _rebalance_to(assets, basis, mask, target)

    np.testing.assert_allclose(realized, [[25.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 5])
    np.testing.assert_allclose(assets[0], target[0])
    np.testing.assert_allclose(basis[0], [50.0, 0.0, 100.0, 0.0, 0.0])
    np.testing.assert_array_equal(assets[1], [150.0, 0.0, 50.0, 0.0, 0.0])
    np.testing.assert_array_equal(basis[1], [75.0, 0.0, 50.0, 0.0, 0.0])


# --- engine -----------------------------------------------------------------


def test_zero_returns_never_create_gains():
    cfg = _config(
        num_runs=2,
        duration_years=12,
        start_age=55,
        alloc_us_stocks=0.5,
        alloc_non_us_stocks=0.2,
        alloc_chf_cash=0.2,
        alloc_gold=0.05,
        alloc_bitcoin=0.05,
        rebalance_strategy="Cash Tent",
        spending_strategy="Vanguard Dynamic",
        initial_pillar_2=300_000.0,
        initial_pillar_3a_accounts=[40_000.0] * 5,
        monthly_ahv_pension=2_000.0,
        enable_smart_selling=True,
    )
    history = run_simulation(cfg, np.zeros((2, 12 * 12, 5)))
    np.testing.assert_allclose(history["realized_gains"], 0.0, atol=1e-6)
    np.testing.assert_allclose(history["unrealized_gains"], 0.0, atol=1e-6)
    np.testing.assert_allclose(history["cost_basis_by_class"], history["liquid_assets_by_class"], atol=1e-6)


def test_year_end_sale_realizes_gain_at_average_cost():
    returns = np.zeros((1, 12, 5))
    returns[0, 0, 0] = 1.0  # US stocks double in month 0: basis / value = 0.5
    history = run_simulation(_config(), returns)

    sale = history["expenses_paid"][0, 0] + history["taxes_paid"][0, 0]
    assert history["realized_gains"][0, 0] == pytest.approx(0.5 * sale)
    assert history["cost_basis_by_class"][0, 0, 0] == pytest.approx(1_000_000.0 - 0.5 * sale)
    assert history["unrealized_gains"][0, 0] == pytest.approx(1_000_000.0 - 0.5 * sale)


def test_rebalancing_realizes_gains():
    returns = np.zeros((1, 12, 5))
    returns[0, 0, 0] = 1.0
    cfg = _config(alloc_us_stocks=0.5, alloc_chf_cash=0.5, rebalance_strategy="Monthly")
    history = run_simulation(cfg, returns)

    sale = history["expenses_paid"][0, 0] + history["taxes_paid"][0, 0]
    assert history["realized_gains"][0, 0] == pytest.approx(125_000.0 + 0.25 * sale)


def test_never_rebalance_without_outflows_keeps_basis_unchanged():
    returns = np.full((1, 24, 5), 0.01)
    cfg = _config(
        duration_years=2,
        annual_base_expenses=0.0,
        alloc_us_stocks=0.6,
        alloc_gold=0.4,
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
    )
    history = run_simulation(cfg, returns)
    np.testing.assert_allclose(history["realized_gains"], 0.0, atol=1e-9)
    np.testing.assert_allclose(history["cost_basis_by_class"][-1, 0, NON_CASH_ASSETS], [600_000.0, 0.0, 400_000.0, 0.0])
    assert history["unrealized_gains"][-1, 0] == pytest.approx(1_000_000.0 * (1.01**24 - 1.0))


def test_dividends_raise_cost_basis():
    cfg = _config(annual_base_expenses=0.0, dividend_yield=0.03)
    history = run_simulation(cfg, np.zeros((1, 12, 5)))
    assert history["income_dividends"][0, 0] == pytest.approx(30_000.0)
    assert history["unrealized_gains"][0, 0] < 0.0
    assert history["realized_gains"][0, 0] < 0.0


def test_bankruptcy_zeroes_non_cash_basis():
    cfg = _config(duration_years=3, annual_base_expenses=900_000.0, alloc_us_stocks=0.5, alloc_gold=0.5)
    history = run_simulation(cfg, np.full((1, 36, 5), 0.005))
    assert history["liquid_assets"][-1, 0] < 0.0
    np.testing.assert_allclose(history["cost_basis_by_class"][-1, 0, NON_CASH_ASSETS], 0.0)
    assert history["unrealized_gains"][-1, 0] == pytest.approx(0.0)

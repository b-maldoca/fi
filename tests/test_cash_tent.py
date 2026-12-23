"""Unit tests for Cash Tent glidepath target weights and Year-0 tax estimation."""

import numpy as np
import pytest

import src.simulation_engine as se
from src.jurisdiction import Switzerland
from src.simulation_engine import SimConfig, estimate_year_0_taxes, get_target_weights, run_simulation
from src.tax_engine import calculate_capital_withdrawal_tax, calculate_income_tax, calculate_wealth_tax
from tests.helpers import make_config


def test_get_target_weights_cash_tent():
    cfg = make_config(
        duration_years=10,
        start_age=65,
        initial_liquid_wealth=1_000_000.0,
        alloc_us_stocks=0.50,
        alloc_non_us_stocks=0.30,
        alloc_chf_cash=0.10,
        alloc_gold=0.10,
        rebalance_strategy="Cash Tent",
        annual_base_expenses=40_000.0,
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
        tent_duration_years=10,
    )
    # Year 0: peak cash = 10 * 40k / 1M = 40%, non-cash scaled proportionally from 90% to 60%.
    w0 = get_target_weights(cfg, 0)
    assert w0[2] == pytest.approx(0.40)
    assert w0[0] == pytest.approx(0.50 * (0.60 / 0.90))
    assert np.sum(w0) == pytest.approx(1.0)

    # Halfway (Year 5): 25% cash; end of tent (Year 10) and beyond (Year 15): 10% base cash.
    assert get_target_weights(cfg, 5)[2] == pytest.approx(0.25)
    w10 = get_target_weights(cfg, 10)
    assert w10[2] == pytest.approx(0.10) and w10[0] == pytest.approx(0.50)
    assert get_target_weights(cfg, 15)[2] == pytest.approx(0.10)


def test_simulation_engine_cash_tent_glidepath():
    cfg = make_config(
        duration_years=4,
        start_age=65,
        initial_liquid_wealth=100_000.0,
        alloc_us_stocks=0.80,
        alloc_chf_cash=0.20,
        rebalance_strategy="Cash Tent",
        enable_smart_selling=False,
        annual_base_expenses=15_000.0,  # 4 * 15k = 60% peak cash
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
        tent_duration_years=4,
    )
    history = run_simulation(cfg, np.zeros((1, 48, 5)))

    # Month-11 rebalance sets the allocation held during year y + 1 (last year targets its own w(3)).
    np.testing.assert_allclose(history["liquid_assets_by_class"][0, 0, [0, 2]], [42_500.0, 42_500.0])
    np.testing.assert_allclose(history["liquid_assets_by_class"][2, 0, [0, 2]], [38_500.0, 16_500.0])
    np.testing.assert_allclose(history["liquid_assets_by_class"][3, 0, [0, 2]], [28_000.0, 12_000.0])


def test_cash_tent_reaches_base_weights_after_tent_duration():
    cfg = make_config(
        duration_years=6,
        start_age=65,
        initial_liquid_wealth=100_000.0,
        alloc_us_stocks=0.80,
        alloc_chf_cash=0.20,
        rebalance_strategy="Cash Tent",
        enable_smart_selling=False,
        annual_base_expenses=10_000.0,
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
        tent_duration_years=3,
    )
    history = run_simulation(cfg, np.zeros((1, 72, 5)))
    by_class = history["liquid_assets_by_class"][:, 0, :]
    cash_share = by_class[:, 2] / by_class.sum(axis=1)
    w_peak = 0.30
    expected = [w_peak - (1 / 3) * (w_peak - 0.20), w_peak - (2 / 3) * (w_peak - 0.20), 0.20, 0.20, 0.20, 0.20]
    np.testing.assert_allclose(cash_share, expected)


def test_cash_tent_peak_includes_exact_year_0_taxes():
    cfg = make_config(
        duration_years=10,
        start_age=50,
        dividend_yield=0.02,
        initial_liquid_wealth=1_000_000.0,
        alloc_us_stocks=0.50,
        alloc_non_us_stocks=0.30,
        alloc_chf_cash=0.10,
        alloc_gold=0.10,
        rebalance_strategy="Cash Tent",
        annual_base_expenses=50_000.0,
        tent_duration_years=10,
    )
    w0 = get_target_weights(cfg, 0)
    expected_cash = min(1.0, 10.0 * (50_000.0 + estimate_year_0_taxes(cfg)) / 1_000_000.0)
    assert w0[2] == pytest.approx(expected_cash)
    assert w0[2] > 0.50
    assert np.sum(w0) == pytest.approx(1.0)


def test_cash_tent_age_65_sizes_peak_against_liquidated_pillar_2():
    cfg = make_config(
        duration_years=10,
        start_age=65,
        dividend_yield=0.015,
        initial_liquid_wealth=0.0,
        initial_pillar_2=1_000_000.0,
        alloc_us_stocks=0.6,
        alloc_non_us_stocks=0.2,
        alloc_chf_cash=0.2,
        rebalance_strategy="Cash Tent",
        annual_base_expenses=50_000.0,
        cantonal_multiplier=1.0,
        municipal_multiplier=1.19,
        tent_duration_years=5,
    )
    w0 = get_target_weights(cfg, 0)
    y0_liquid = Switzerland().year_0_liquid_wealth(cfg)
    expected_cash = min(1.0, 5.0 * (50_000.0 + estimate_year_0_taxes(cfg)) / y0_liquid)
    assert w0[2] == pytest.approx(expected_cash)
    assert w0[2] > 0.20
    assert np.sum(w0) == pytest.approx(1.0)


def test_estimate_year_0_taxes_edge_values():
    # Zero liquid wealth at age 40 -> minimum AHV non-worker contribution (568.05 CHF, 2027 scale + 5%).
    cfg_zero = make_config(start_age=40, initial_liquid_wealth=0.0)
    assert estimate_year_0_taxes(cfg_zero) == pytest.approx(568.05)

    # Start age 65 with zero dividend/cash interest -> wealth tax + income tax on 26k AHV pension (13x 2k, no AHV contrib).
    cfg_ret = make_config(
        start_age=65,
        initial_liquid_wealth=1_000_000.0,
        cash_rate=0.0,
        monthly_ahv_pension=2_000.0,
        cantonal_multiplier=1.0,
        municipal_multiplier=1.19,
    )
    expected = float(calculate_wealth_tax(1_000_000.0, 1.0, 1.19) + calculate_income_tax(26_000.0, 1.0, 1.19))
    assert estimate_year_0_taxes(cfg_ret) == pytest.approx(expected)


def test_year_0_liquid_wealth_and_taxes_at_age_60_to_64():
    cfg_with_3a = make_config(
        duration_years=5,
        start_age=62,
        dividend_yield=0.015,
        initial_liquid_wealth=500_000.0,
        initial_pillar_2=200_000.0,
        initial_pillar_3a_accounts=[50_000.0, 50_000.0],
        alloc_us_stocks=0.60,
        alloc_non_us_stocks=0.20,
        alloc_chf_cash=0.20,
        rebalance_strategy="Cash Tent",
        annual_base_expenses=40_000.0,
        monthly_ahv_pension=2_000.0,
        tent_duration_years=5,
    )
    cfg_no_3a = SimConfig(**(cfg_with_3a.__dict__ | {"initial_pillar_3a_accounts": []}))

    cap_tax_50k = float(calculate_capital_withdrawal_tax(50_000.0, 0.95, 1.19))
    assert Switzerland().year_0_liquid_wealth(cfg_with_3a) == pytest.approx(500_000.0 + 50_000.0 - cap_tax_50k)
    assert estimate_year_0_taxes(cfg_with_3a) > estimate_year_0_taxes(cfg_no_3a)
    assert np.sum(get_target_weights(cfg_with_3a, 0)) == pytest.approx(1.0)

    # Under Yearly rebalancing with 0% cash return, estimate + capital withdrawal tax matches simulated Year 0 tax.
    cfg_yearly = SimConfig(**(cfg_with_3a.__dict__ | {"rebalance_strategy": "Yearly", "cash_rate": 0.0}))
    history = run_simulation(cfg_yearly, np.zeros((1, 60, 5)), np.zeros((1, 5)))
    assert estimate_year_0_taxes(cfg_yearly) + cap_tax_50k == pytest.approx(history["taxes_paid"][0, 0], rel=1e-5)


def test_target_weights_computed_once_per_year(monkeypatch):
    calls = []
    real = se.get_target_weights
    monkeypatch.setattr(se, "get_target_weights", lambda c, y: calls.append(y) or real(c, y))
    cfg = make_config(
        duration_years=10,
        start_age=50,
        initial_liquid_wealth=1_000_000.0,
        alloc_us_stocks=0.8,
        alloc_chf_cash=0.2,
        rebalance_strategy="Cash Tent",
        annual_base_expenses=40_000.0,
    )
    se.run_simulation(cfg, np.zeros((1, 120, 5)))
    assert calls == list(range(10))


def test_month_11_dividend_tax_assessed_before_next_year_rebalance_and_cash_tent_year0_tax():
    cfg_zero_cash = make_config(
        duration_years=2,
        start_age=50,
        dividend_yield=0.04,
        cash_rate=0.0,
        initial_liquid_wealth=2_000_000.0,
        alloc_us_stocks=0.80,
        alloc_chf_cash=0.20,
        rebalance_strategy="Cash Tent",
        tent_duration_years=2,
        annual_base_expenses=100_000.0,
    )
    h_zero = run_simulation(cfg_zero_cash, np.zeros((1, 24, 5)), np.zeros((1, 2)))
    assert h_zero["taxes_paid"][0, 0] == pytest.approx(estimate_year_0_taxes(cfg_zero_cash), rel=1e-9)

    cfg = SimConfig(**(cfg_zero_cash.__dict__ | {"cash_rate": 0.01}))
    ret = np.zeros((1, 24, 5))
    ret[:, :, 2] = (1.01) ** (1.0 / 12.0) - 1.0
    h = run_simulation(cfg, ret, np.zeros((1, 2)))
    assert h["taxes_paid"][0, 0] == pytest.approx(estimate_year_0_taxes(cfg), rel=2e-3)
    assert h["income_interest"][0, 0] > 0.0

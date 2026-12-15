"""Unit tests for spending strategies (Dynamic Floor & Ceiling and Vanguard Dynamic)."""

import numpy as np
import pytest

from src.simulation_engine import estimate_year_0_taxes, run_simulation
from tests.helpers import make_config


def test_dynamic_floor_and_ceiling_cuts_spending_below_watermark():
    cfg = make_config(
        spending_strategy="Dynamic (Floor & Ceiling)",
        dynamic_expense_floor_pct=0.8,
        initial_liquid_wealth=100_000.0,
        alloc_chf_cash=1.0,
        rebalance_strategy="Never",
        annual_base_expenses=10_000.0,
    )
    history = run_simulation(cfg, np.full((1, 12, 5), -0.10))
    assert history["expenses_paid"][0, 0] == pytest.approx(8_000.0)


def test_dynamic_floor_and_ceiling_expands_spending_above_watermark():
    cfg = make_config(
        duration_years=2,
        start_age=65,
        initial_liquid_wealth=1_000_000.0,
        spending_strategy="Dynamic (Floor & Ceiling)",
        annual_base_expenses=50_000.0,
        dynamic_expense_floor_pct=0.80,
        dynamic_expense_ceiling_pct=1.25,
    )
    ret = np.zeros((1, 24, 5))
    ret[:, 0, 0] = 0.20  # +20% jump puts Year 0 strictly above starting watermark
    h = run_simulation(cfg, ret, np.zeros((1, 2)))
    assert h["expenses_paid"][0, 0] == pytest.approx(50_000.0 * 1.25)


def test_below_watermark_tracking_and_dynamic_cut_across_years():
    ret = np.zeros((1, 24, 5))
    ret[0, 12:, :] = -0.057  # ~-50% in Year 1
    cfg = make_config(
        duration_years=2,
        spending_strategy="Dynamic (Floor & Ceiling)",
        dynamic_expense_floor_pct=0.5,
        initial_liquid_wealth=1_000_000.0,
        rebalance_strategy="Never",
        annual_base_expenses=50_000.0,
    )
    history = run_simulation(cfg, ret, np.zeros((1, 2)))
    assert history["below_watermark"][:, 0].tolist() == [False, True]
    assert history["expenses_paid"][0, 0] == pytest.approx(50_000.0)
    assert history["expenses_paid"][1, 0] == pytest.approx(25_000.0)


def test_vanguard_spending_depleted_portfolio_respects_floor():
    cfg = make_config(
        duration_years=3,
        start_age=50,
        spending_strategy="Vanguard Dynamic",
        vanguard_target_rate=0.04,
        vanguard_floor_pct=0.05,
        vanguard_ceiling_pct=0.05,
        annual_base_expenses=50_000.0,
        initial_liquid_wealth=0.0,
    )
    history = run_simulation(cfg, np.zeros((1, 36, 5)))
    assert history["expenses_paid"][0, 0] == pytest.approx(47_500.0)
    assert history["expenses_paid"][1, 0] == pytest.approx(45_125.0)


def test_vanguard_spending_boom_respects_ceiling():
    cfg = make_config(
        duration_years=3,
        start_age=50,
        spending_strategy="Vanguard Dynamic",
        vanguard_target_rate=0.04,
        vanguard_floor_pct=0.05,
        vanguard_ceiling_pct=0.05,
        initial_liquid_wealth=1_000_000.0,
        rebalance_strategy="Never",
        annual_base_expenses=40_000.0,
    )
    ret = np.zeros((1, 36, 5))
    ret[0, 0, 0] = 0.50  # 1.5M NW -> 60k target capped at 40k * 1.05 = 42k
    history = run_simulation(cfg, ret)
    assert history["expenses_paid"][0, 0] == pytest.approx(42_000.0)


def test_vanguard_dynamic_net_target_rate_no_tax_double_counting():
    total_nw, base_exp = 3_000_000.0, 85_000.0
    cfg = make_config(
        duration_years=2,
        dividend_yield=0.015,
        cash_rate=0.0,
        spending_strategy="Vanguard Dynamic",
        vanguard_target_rate=base_exp / total_nw,
        vanguard_floor_pct=0.05,
        vanguard_ceiling_pct=0.05,
        initial_liquid_wealth=2_450_000.0,
        initial_pillar_2=450_000.0,
        initial_pillar_3a_accounts=[20_000.0] * 5,
        alloc_us_stocks=0.50,
        alloc_non_us_stocks=0.30,
        alloc_chf_cash=0.10,
        alloc_gold=0.03,
        alloc_bitcoin=0.07,
        rebalance_strategy="Never",
        annual_base_expenses=base_exp,
        monthly_ahv_pension=2_000.0,
    )
    history = run_simulation(cfg, np.zeros((1, 24, 5)), np.zeros((1, 2)))
    assert history["expenses_paid"][0, 0] == pytest.approx(base_exp)
    assert history["taxes_paid"][0, 0] == pytest.approx(estimate_year_0_taxes(cfg), rel=1e-3)


def test_vanguard_zero_base_expenses_and_zero_equity_pension_fallback():
    cfg = make_config(
        start_age=50,
        initial_liquid_wealth=1_000_000.0,
        initial_pillar_2=100_000.0,
        alloc_chf_cash=1.0,  # 0% target equities -> 50/50 US/ex-US pension fallback
        spending_strategy="Vanguard Dynamic",
        annual_base_expenses=0.0,
        vanguard_target_rate=0.04,
        vanguard_floor_pct=0.05,
        vanguard_ceiling_pct=0.05,
    )
    ret = np.zeros((1, 12, 5))
    ret[:, 0, 0] = 0.10  # +10% US, 0% ex-US -> 50/50 pension grows +5%
    h = run_simulation(cfg, ret, np.zeros((1, 1)))
    assert h["pillar_2"][0, 0] == pytest.approx(105_000.0)
    assert h["expenses_paid"][0, 0] == pytest.approx(0.04 * 1_105_000.0)

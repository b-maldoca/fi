"""Unit tests for `SimConfig` defaults, validation, and matrix input validation."""

import numpy as np
import pytest

from src.simulation_engine import SimConfig, run_simulation
from tests.helpers import make_config


def test_sim_config_defaults_and_mutable_field_isolation():
    cfg = SimConfig(num_runs=1, duration_years=1, inflation_mean=0.0, inflation_std=0.0, start_age=50, dividend_yield=0.0, alloc_us_stocks=1.0)
    assert cfg.country == "CH"
    assert (cfg.cantonal_multiplier, cfg.municipal_multiplier) == (0.95, 1.19)
    assert cfg.bracket_indexation == 1.0
    assert cfg.real_chf_appreciation == 0.0
    assert cfg.initial_pillar_3a_accounts == []
    # default_factory: instances must not share one mutable list.
    other = SimConfig(num_runs=1, duration_years=1, inflation_mean=0.0, inflation_std=0.0, start_age=50, dividend_yield=0.0, alloc_us_stocks=1.0)
    assert cfg.initial_pillar_3a_accounts is not other.initial_pillar_3a_accounts
    # Explicit None is normalized to an empty list.
    assert make_config(initial_pillar_3a_accounts=None).initial_pillar_3a_accounts == []


def test_sim_config_accepts_boundary_values():
    cfg = make_config(
        start_age=50,
        vanguard_floor_pct=1.0,
        inflation_mean=-0.5,
        cash_rate=-0.0075,
        btc_equity_corr=-1.0,
    )
    assert cfg.vanguard_floor_pct == 1.0
    assert make_config(btc_equity_corr=1.0).btc_equity_corr == 1.0


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"num_runs": 0}, "must be positive integers"),
        ({"duration_years": -1}, "must be positive integers"),
        ({"num_runs": True}, "must be an integer"),
        ({"duration_years": 10.5}, "must be an integer"),
        ({"start_age": -5}, "start_age.*cannot be negative"),
        ({"tent_duration_years": -1}, "tent_duration_years.*cannot be negative"),
        ({"seed": -5}, "seed.*cannot be negative"),
        ({"annual_base_expenses": float("nan")}, "must be finite"),
        ({"initial_liquid_wealth": float("inf")}, "must be finite"),
        ({"initial_pillar_3a_accounts": [10_000.0, float("nan")]}, "must be finite"),
        ({"inflation_std": -0.01}, "inflation_std.*cannot be negative"),
        ({"inflation_mean": -1.0}, "inflation_mean"),
        ({"cash_rate": -1.5}, "cash_rate"),
        ({"real_chf_appreciation": 1.0}, "real_chf_appreciation"),
        ({"btc_equity_corr": 1.1}, "btc_equity_corr"),
        ({"btc_equity_corr": -1.1}, "btc_equity_corr"),
        ({"vanguard_floor_pct": -0.1}, "Vanguard Dynamic Spending parameters cannot be negative"),
        ({"vanguard_floor_pct": 1.01}, "vanguard_floor_pct"),
        ({"initial_liquid_wealth": -10_000.0}, "Initial asset balances cannot be negative"),
        ({"initial_pillar_2": -50_000.0}, "Initial asset balances cannot be negative"),
        ({"initial_pillar_3a_accounts": [10_000.0, -500.0]}, "Initial asset balances cannot be negative"),
        ({"annual_base_expenses": -1_000.0}, "cannot be negative"),
        ({"monthly_ahv_pension": -500.0}, "cannot be negative"),
        ({"dividend_yield": -0.01}, "cannot be negative"),
        ({"dividend_yield": 1.0}, "dividend_yield.*strictly less than 1.0"),
        ({"dividend_yield": 1.5}, "dividend_yield.*strictly less than 1.0"),
        ({"cantonal_multiplier": -0.1}, "Tax multipliers cannot be negative"),
        ({"municipal_multiplier": -0.5}, "Tax multipliers cannot be negative"),
        ({"bracket_indexation": -0.1}, "bracket_indexation"),
        ({"rebalance_threshold": -0.05}, "cannot be negative"),
        ({"dynamic_expense_floor_pct": -0.1}, "cannot be negative"),
        ({"dynamic_expense_ceiling_pct": -0.2}, "cannot be negative"),
        ({"alloc_us_stocks": 1.2, "alloc_non_us_stocks": -0.2}, "cannot be negative"),
        ({"alloc_us_stocks": 0.5, "alloc_non_us_stocks": 0.4}, "Asset allocations must sum to exactly 1.0"),
        ({"spending_strategy": "InvalidStrategy"}, "Invalid spending_strategy"),
        (
            {
                "spending_strategy": "Dynamic (Floor & Ceiling)",
                "dynamic_expense_floor_pct": 1.20,
                "dynamic_expense_ceiling_pct": 0.90,
            },
            "dynamic_expense_floor_pct",
        ),
        ({"rebalance_strategy": "BiWeekly"}, "Invalid rebalance_strategy"),
        ({"health_insurance_monthly": -1.0}, "health_insurance_monthly"),
        ({"health_insurance_real_growth": -1.0}, "health_insurance_real_growth"),
        ({"country": "AT", "initial_pillar_2": 100_000.0}, "Swiss-only"),
        ({"country": "AT", "initial_pillar_3a_accounts": [10_000.0]}, "Swiss-only"),
        ({"us_dividend_withholding_rate": 1.0}, "us_dividend_withholding_rate"),
        ({"us_withholding_credit": "yes"}, "us_withholding_credit"),
        ({"ahv_claiming_age": 62}, "ahv_claiming_age"),
        ({"ahv_claiming_age": 71}, "ahv_claiming_age"),
        ({"ahv_claiming_age": True}, "ahv_claiming_age.*must be an integer"),
        ({"ahv_claiming_age": 65.5}, "ahv_claiming_age.*must be an integer"),
        ({"annual_fee_rate": -0.001}, "annual_fee_rate"),
        ({"annual_fee_rate": 1.0}, "annual_fee_rate"),
        ({"annual_fee_rate": float("nan")}, "must be finite"),
    ],
)
def test_sim_config_validation_rejects_invalid_inputs(overrides, match):
    with pytest.raises(ValueError, match=match):
        make_config(**overrides)


def test_run_simulation_matrix_shape_validation():
    cfg = make_config(num_runs=2, duration_years=5, start_age=50)
    with pytest.raises(ValueError, match="return_matrix shape"):
        run_simulation(cfg, np.zeros((2, 48, 5)))
    with pytest.raises(ValueError, match="inflation_matrix shape"):
        run_simulation(cfg, np.zeros((2, 60, 5)), np.zeros((2, 4)))


def test_simulation_engine_int_casting():
    """Passing strict Python ints from UI widgets must not raise UFuncOutputCastingError."""
    cfg = make_config(
        initial_liquid_wealth=0,
        initial_pillar_2=500_000,
        initial_pillar_3a_accounts=[20_000, 20_000],
        annual_base_expenses=0,
        monthly_ahv_pension=0,
        rebalance_strategy="Never",
    )
    history = run_simulation(cfg, np.full((1, 12, 5), 0.05))
    assert np.all(np.isfinite(history["net_worth"]))
    assert history["pillar_2"][0, 0] == pytest.approx(500_000.0 * 1.05**12)
    assert history["pillar_3a"][0, 0] == pytest.approx(40_000.0 * 1.05**12)

"""Unit tests for parametric Monte Carlo return/inflation generators and fallback inflation."""

import numpy as np
import pytest

from src.historic_returns import HISTORIC_RETURNS_US_CHF
from src.simulation_engine import (
    generate_monte_carlo_inflation,
    generate_monte_carlo_returns,
    historic_lognormal_params,
    run_simulation,
)
from tests.helpers import make_config

_MC_BASE = dict(
    num_runs=20,
    duration_years=10,
    ret_us=0.07,
    ret_non_us=0.06,
    ret_cash=0.01,
    ret_gold=0.06,
    ret_btc=0.10,
    vol_eq=0.15,
    vol_gold=0.15,
    vol_btc=0.60,
)


def test_monte_carlo_returns_shape_bounds_and_seed_reproducibility():
    r1 = generate_monte_carlo_returns(**_MC_BASE, seed=42)
    r2 = generate_monte_carlo_returns(**_MC_BASE, seed=42)
    r3 = generate_monte_carlo_returns(**_MC_BASE, seed=999)

    assert r1.shape == (20, 120, 5)
    assert np.all(r1 > -1.0)
    np.testing.assert_array_equal(r1, r2)
    assert not np.array_equal(r1, r3)
    np.testing.assert_allclose(r1[:, :, 2], (1.01) ** (1.0 / 12.0) - 1.0)


@pytest.mark.parametrize(
    "col, kwarg, target_rho",
    [
        (1, "exus_equity_corr", 0.75),
        (1, "exus_equity_corr", -0.60),
        (3, "gold_equity_corr", 0.60),
        (3, "gold_equity_corr", -0.50),
        (4, "btc_equity_corr", 0.80),
        (4, "btc_equity_corr", -0.80),
    ],
)
def test_monte_carlo_asset_equity_correlations(col, kwarg, target_rho):
    params = _MC_BASE | {"num_runs": 200, "duration_years": 25, "seed": 42, kwarg: target_rho}
    mat = generate_monte_carlo_returns(**params)
    us_log = np.log1p(mat[:, :, 0].ravel())
    other_log = np.log1p(mat[:, :, col].ravel())
    observed = float(np.corrcoef(us_log, other_log)[0, 1])
    assert observed == pytest.approx(target_rho, abs=0.03)


def test_monte_carlo_inflation_rng_stream_is_independent_of_returns():
    num_runs, duration_years, seed = 200, 20, 42
    mc_ret = generate_monte_carlo_returns(**(_MC_BASE | {"num_runs": num_runs, "duration_years": duration_years}), seed=seed)
    mc_inf = generate_monte_carlo_inflation(num_runs, duration_years, inflation_mean=0.025, inflation_std=0.01, seed=seed)

    assert mc_inf.shape == (num_runs, duration_years)
    drift_us = np.log(1.07) - 0.5 * 0.15**2
    z_us = (np.log1p(mc_ret[:, :duration_years, 0]) - drift_us / 12.0) / (0.15 / np.sqrt(12.0))
    z_inf = (mc_inf - 0.025) / 0.01
    assert abs(float(np.corrcoef(z_us.ravel(), z_inf.ravel())[0, 1])) < 0.2


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"num_runs": 0}, "num_runs must be positive"),
        ({"duration_years": 0}, "duration_years must be positive"),
        ({"seed": -1}, "seed must be non-negative"),
        ({"ret_us": -1.0}, "Expected annual returns must be greater than -100%"),
        ({"ret_gold": float("nan")}, "Expected annual returns must be greater than -100%"),
        ({"vol_eq": -0.15}, "Volatilities cannot be negative"),
        ({"vol_btc": float("inf")}, "Volatilities cannot be negative"),
        ({"exus_equity_corr": 1.2}, "Asset correlations must be between -1.0 and 1.0"),
        ({"gold_equity_corr": -1.2}, "Asset correlations must be between -1.0 and 1.0"),
        ({"btc_equity_corr": float("nan")}, "Asset correlations must be between -1.0 and 1.0"),
    ],
)
def test_generate_monte_carlo_returns_validation(overrides, match):
    with pytest.raises(ValueError, match=match):
        generate_monte_carlo_returns(**(_MC_BASE | overrides))


@pytest.mark.parametrize(
    "args, kwargs, match",
    [
        ((0, 10), {}, "num_runs must be positive"),
        ((10, 0), {}, "duration_years must be positive"),
        ((10, 10), {"inflation_mean": -1.0}, "inflation_mean"),
        ((10, 10), {"inflation_mean": float("nan")}, "inflation_mean"),
        ((10, 10), {"inflation_std": -0.01}, "inflation_std cannot be negative"),
        ((10, 10), {"seed": -1}, "seed must be non-negative"),
    ],
)
def test_generate_monte_carlo_inflation_validation(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        generate_monte_carlo_inflation(*args, **kwargs)


def test_historic_lognormal_params_round_trips_through_mc_generator():
    """Params estimated from history must regenerate that history's arithmetic mean and log-vol."""
    mean, vol = historic_lognormal_params(HISTORIC_RETURNS_US_CHF)
    assert mean == pytest.approx(float(np.mean(HISTORIC_RETURNS_US_CHF)))
    assert vol < float(np.std(HISTORIC_RETURNS_US_CHF, ddof=1))

    mc = generate_monte_carlo_returns(4000, 20, mean, 0.06, 0.01, 0.05, 0.07, vol, 0.15, 0.5, seed=7)
    annual = np.prod(1.0 + mc[:, :, 0].reshape(4000, 20, 12), axis=2) - 1.0
    assert float(annual.mean()) == pytest.approx(mean, abs=0.003)
    assert float(np.log1p(annual).std()) == pytest.approx(vol, abs=0.003)


def test_historic_lognormal_params_validation():
    with pytest.raises(ValueError, match="at least 2"):
        historic_lognormal_params(np.array([0.05]))
    with pytest.raises(ValueError, match="greater than -100%"):
        historic_lognormal_params(np.array([0.05, -1.0]))


def test_run_simulation_fallback_inflation_matches_generator_and_clamps_deflation():
    cfg = make_config(
        num_runs=5,
        duration_years=3,
        inflation_mean=0.05,
        inflation_std=0.015,
        start_age=45,
        dividend_yield=0.01,
        annual_base_expenses=50_000.0,
        seed=77,
    )
    zeros = np.zeros((5, 36, 5))

    # inflation_matrix=None delegates to generate_monte_carlo_inflation and applies mean/std.
    h1 = run_simulation(cfg, zeros, inflation_matrix=None)
    h2 = run_simulation(cfg, zeros, inflation_matrix=None)
    inf_explicit = generate_monte_carlo_inflation(
        cfg.num_runs, cfg.duration_years, cfg.inflation_mean, cfg.inflation_std, seed=cfg.seed
    )
    h_explicit = run_simulation(cfg, zeros, inflation_matrix=inf_explicit)
    np.testing.assert_array_equal(h1["net_worth"], h2["net_worth"])
    np.testing.assert_array_equal(h1["expenses_paid"], h2["expenses_paid"])
    np.testing.assert_array_equal(h1["net_worth"], h_explicit["net_worth"])
    np.testing.assert_array_equal(h1["expenses_paid"], h_explicit["expenses_paid"])

    # Non-zero fallback inflation actually scales expenses above the 0%-inflation baseline.
    h_zero = run_simulation(make_config(num_runs=5, duration_years=3, start_age=45, dividend_yield=0.01, annual_base_expenses=50_000.0, seed=77), zeros, inflation_matrix=None)
    assert np.all(h1["expenses_paid"][-1] > h_zero["expenses_paid"][-1])

    # Extreme deflation (-150%) is clamped so inflation_factors stay strictly positive.
    h_defl = run_simulation(cfg, zeros, inflation_matrix=np.full((5, 3), -1.50))
    assert np.all(h_defl["expenses_paid"] > 0.0)

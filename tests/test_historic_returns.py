"""Unit tests for historic return matrices, stationary bootstrap, PPP scaling, and BTC copula."""

import numpy as np
import pytest

from src.historic_returns import (
    BITCOIN_NOMINAL_MEAN,
    BITCOIN_VOL,
    HISTORIC_REAL_CHF_APPRECIATION,
    HISTORIC_RETURNS_GOLD_CHF,
    HISTORIC_RETURNS_NON_US_CHF,
    HISTORIC_RETURNS_US_CHF,
    HISTORIC_SWISS_INFLATION,
    HISTORIC_YEARS,
    MONTHLY_CASH_CHF,
    POLITIS_WHITE_BLOCK_YEARS,
    compute_effective_sample_size,
    generate_bootstrapped_data,
    get_historic_inflation_matrix,
    get_historic_return_matrix,
    ppp_adjusted_annual_returns,
)
from src.historic_returns_common import _generate_lognormal_monthly_returns
from src.simulation_engine import historic_lognormal_params, run_simulation
from tests.helpers import make_config


def test_historic_return_matrix_bounds_and_btc_seeds():
    m1 = get_historic_return_matrix(10, seed=42)
    m2 = get_historic_return_matrix(10, seed=42)
    m3 = get_historic_return_matrix(10, seed=99)

    np.testing.assert_array_equal(m1, m2)
    assert not np.array_equal(m1[:, :, 4], m3[:, :, 4])
    assert np.all(m1 > -1.0)
    assert np.all(m1[:, :, 2] >= 0.0)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"duration_years": 0}, "Duration must be a positive integer"),
        ({"duration_years": -5}, "Duration must be a positive integer"),
        ({"duration_years": len(HISTORIC_YEARS) + 10}, "exceeds available historic data"),
        ({"duration_years": 10, "seed": -1}, "seed"),
        ({"duration_years": 10, "btc_equity_corr": 1.5}, "btc_equity_corr"),
        ({"duration_years": 10, "btc_mean": -1.0}, "must be greater than -1.0"),
        ({"duration_years": 10, "btc_vol": -0.1}, "cannot be negative"),
    ],
)
def test_get_historic_return_matrix_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        get_historic_return_matrix(**kwargs)


@pytest.mark.parametrize(
    "duration, match",
    [
        (0, "Duration must be a positive integer"),
        (-3, "Duration must be a positive integer"),
        (len(HISTORIC_YEARS) + 1, "exceeds available historic data"),
    ],
)
def test_get_historic_inflation_matrix_validation(duration, match):
    with pytest.raises(ValueError, match=match):
        get_historic_inflation_matrix(duration)


def test_bootstrapped_data_shape_bounds_seeds_and_joint_year_alignment():
    ret1, inf1 = generate_bootstrapped_data(num_runs=25, duration_years=12, seed=42)
    ret2, inf2 = generate_bootstrapped_data(num_runs=25, duration_years=12, seed=42)
    ret3, inf3 = generate_bootstrapped_data(num_runs=25, duration_years=12, seed=999)

    assert ret1.shape == (25, 144, 5)
    assert inf1.shape == (25, 12)
    assert np.all(np.isfinite(ret1)) and np.all(np.isfinite(inf1))
    assert np.all(ret1 > -1.0)
    assert np.all(ret1[:, :, 2] >= 0.0)
    assert np.all(ret1[:, :, 2] <= np.max(MONTHLY_CASH_CHF) + 1e-9)
    np.testing.assert_array_equal(ret1, ret2)
    np.testing.assert_array_equal(inf1, inf2)
    assert not np.array_equal(ret1, ret3)
    assert not np.array_equal(inf1, inf3)

    # Every sampled (US, Non-US, inflation) triple must come from the same historical calendar year.
    us_annual = np.prod(1.0 + ret1[:, :, 0].reshape(25, 12, 12), axis=2) - 1.0
    non_us_annual = np.prod(1.0 + ret1[:, :, 1].reshape(25, 12, 12), axis=2) - 1.0
    for r in range(25):
        for y in range(12):
            matches = (
                np.isclose(HISTORIC_RETURNS_US_CHF, us_annual[r, y], atol=1e-6)
                & np.isclose(HISTORIC_RETURNS_NON_US_CHF, non_us_annual[r, y], atol=1e-6)
                & np.isclose(HISTORIC_SWISS_INFLATION, inf1[r, y], atol=1e-6)
            )
            assert np.any(matches), f"Run {r} year {y} did not match any joint historical year"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"num_runs": 0, "duration_years": 10}, "must be positive integers"),
        ({"num_runs": 10, "duration_years": -2}, "must be positive integers"),
        ({"num_runs": 10, "duration_years": 10, "seed": -1}, "seed"),
        ({"num_runs": 10, "duration_years": 10, "block_size_years": 0}, "block_size_years"),
        ({"num_runs": 10, "duration_years": 10, "block_size_years": len(HISTORIC_YEARS) + 1}, "block_size_years"),
        ({"num_runs": 10, "duration_years": 10, "btc_equity_corr": -1.5}, "btc_equity_corr"),
    ],
)
def test_generate_bootstrapped_data_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        generate_bootstrapped_data(**kwargs)


def test_bootstrapping_simulation_integration():
    cfg = make_config(
        num_runs=50,
        duration_years=25,
        start_age=45,
        dividend_yield=0.015,
        initial_liquid_wealth=1_500_000.0,
        initial_pillar_2=300_000.0,
        initial_pillar_3a_accounts=[50_000.0, 50_000.0],
        alloc_us_stocks=0.6,
        alloc_non_us_stocks=0.3,
        alloc_chf_cash=0.1,
        rebalance_strategy="Yearly",
        annual_base_expenses=70_000.0,
        monthly_ahv_pension=2_200.0,
    )
    ret, inf = generate_bootstrapped_data(cfg.num_runs, cfg.duration_years, seed=42)
    history = run_simulation(cfg, ret, inf)
    assert history["net_worth"].shape == (25, 50)
    assert np.all(np.isfinite(history["net_worth"]))
    assert np.all(history["taxes_paid"] >= 0.0)


def test_real_chf_appreciation_ppp_adjustment():
    raw_mat = get_historic_return_matrix(10, seed=42, real_chf_appreciation=None)
    hist_mat = get_historic_return_matrix(10, seed=42, real_chf_appreciation=HISTORIC_REAL_CHF_APPRECIATION)
    np.testing.assert_allclose(raw_mat, hist_mat, atol=1e-12)

    # PPP-neutral (0.0) scales foreign-priced sleeves (0, 1, 3) and leaves CHF cash (2) and BTC (4) untouched.
    ppp_mat = get_historic_return_matrix(10, seed=42, real_chf_appreciation=0.0)
    expected_ann_adj = 1.0 / (1.0 - HISTORIC_REAL_CHF_APPRECIATION)
    for col in (0, 1, 3):
        raw_yr0 = np.prod(1.0 + raw_mat[0, :12, col])
        ppp_yr0 = np.prod(1.0 + ppp_mat[0, :12, col])
        assert ppp_yr0 / raw_yr0 == pytest.approx(expected_ann_adj, abs=1e-10)
    for col in (2, 4):
        np.testing.assert_allclose(raw_mat[:, :, col], ppp_mat[:, :, col], atol=1e-12)

    boot_raw, _ = generate_bootstrapped_data(5, 10, seed=7, real_chf_appreciation=None)
    boot_ppp, _ = generate_bootstrapped_data(5, 10, seed=7, real_chf_appreciation=0.0)
    for col in (0, 1, 3):
        raw_yr0 = np.prod(1.0 + boot_raw[0, :12, col])
        ppp_yr0 = np.prod(1.0 + boot_ppp[0, :12, col])
        assert ppp_yr0 / raw_yr0 == pytest.approx(expected_ann_adj, abs=1e-10)


def test_ppp_adjusted_annual_returns_matches_monthly_engine_adjustment():
    """The annual helper calibrating MC defaults must equal compounding the monthly PPP adjustment."""
    total_years = len(HISTORIC_RETURNS_US_CHF)
    for target in (0.0, -0.01, 0.015, HISTORIC_REAL_CHF_APPRECIATION):
        mat = get_historic_return_matrix(total_years, seed=0, real_chf_appreciation=target)
        for col, annual in (
            (0, HISTORIC_RETURNS_US_CHF),
            (1, HISTORIC_RETURNS_NON_US_CHF),
            (3, HISTORIC_RETURNS_GOLD_CHF),
        ):
            compounded = np.prod(1.0 + mat[0, :, col].reshape(total_years, 12), axis=1) - 1.0
            np.testing.assert_allclose(compounded, ppp_adjusted_annual_returns(annual, target), atol=1e-8)

    np.testing.assert_allclose(
        ppp_adjusted_annual_returns(HISTORIC_RETURNS_US_CHF, HISTORIC_REAL_CHF_APPRECIATION),
        HISTORIC_RETURNS_US_CHF,
    )

    # PPP neutrality lifts the arithmetic mean of foreign sleeves without changing log-volatility.
    raw_mean, raw_vol = historic_lognormal_params(HISTORIC_RETURNS_US_CHF)
    adj_mean, adj_vol = historic_lognormal_params(ppp_adjusted_annual_returns(HISTORIC_RETURNS_US_CHF, 0.0))
    assert adj_mean == pytest.approx((1.0 + raw_mean) / (1.0 - HISTORIC_REAL_CHF_APPRECIATION) - 1.0)
    assert adj_vol == pytest.approx(raw_vol)

    with pytest.raises(ValueError, match="real_chf_appreciation"):
        ppp_adjusted_annual_returns(HISTORIC_RETURNS_US_CHF, 1.0)


def test_compute_effective_sample_size_and_validation():
    stats = compute_effective_sample_size(total_years=104, duration_years=40, success_rate_pct=90.0)
    assert stats["n_cohorts"] == 65
    assert stats["n_eff"] == pytest.approx(2.6)
    assert 0.0 <= stats["ci_low_pct"] < 90.0 < stats["ci_high_pct"] <= 100.0
    assert stats["ci_high_pct"] - stats["ci_low_pct"] > 40.0

    with pytest.raises(ValueError, match="must be positive"):
        compute_effective_sample_size(0, 10)
    with pytest.raises(ValueError, match="must be positive"):
        compute_effective_sample_size(104, 0)
    with pytest.raises(ValueError, match="cannot exceed total_years"):
        compute_effective_sample_size(50, 60)


def test_stationary_bootstrap_circular_wrap_around():
    assert POLITIS_WHITE_BLOCK_YEARS == 5
    total_years = len(HISTORIC_RETURNS_US_CHF)
    ret_mat, _ = generate_bootstrapped_data(num_runs=200, duration_years=20, seed=42, block_size_years=5)
    us_annual = np.prod(1.0 + ret_mat[:, :, 0].reshape(200, 20, 12), axis=2) - 1.0

    # Year T-1 (2025) must wrap around to index 0 (1922) whenever a geometric block continues past the end.
    indices = np.argmin(np.abs(HISTORIC_RETURNS_US_CHF[None, None, :] - us_annual[:, :, None]), axis=2)
    assert np.any((indices[:, :-1] == total_years - 1) & (indices[:, 1:] == 0))


def test_bitcoin_defaults_correlation_and_custom_params():
    assert BITCOIN_NOMINAL_MEAN == pytest.approx(0.07)
    assert BITCOIN_VOL == pytest.approx(0.50)

    hist_pos = get_historic_return_matrix(30, seed=42, btc_equity_corr=0.80)
    hist_neg = get_historic_return_matrix(30, seed=42, btc_equity_corr=-0.80)
    assert float(np.corrcoef(np.log1p(hist_pos[0, :, 0]), np.log1p(hist_pos[0, :, 4]))[0, 1]) > 0.65
    assert float(np.corrcoef(np.log1p(hist_neg[0, :, 0]), np.log1p(hist_neg[0, :, 4]))[0, 1]) < -0.65

    expected_monthly = (1.12) ** (1.0 / 12.0) - 1.0
    np.testing.assert_allclose(
        get_historic_return_matrix(10, seed=42, btc_mean=0.12, btc_vol=0.0)[:, :, 4], expected_monthly, atol=1e-12
    )
    boot_zero_vol, _ = generate_bootstrapped_data(5, 10, seed=42, btc_mean=0.12, btc_vol=0.0)
    np.testing.assert_allclose(boot_zero_vol[:, :, 4], expected_monthly, atol=1e-12)


def test_gaussian_copula_full_sample_standardization_preserves_long_horizon_moments():
    rng1, rng2 = np.random.default_rng(999), np.random.default_rng(999)
    base_shocks = np.sin(np.linspace(0.1, 20.0, 240)) * 0.04
    us_crash = np.expm1(-0.05 + base_shocks)[np.newaxis, :]
    us_boom = np.expm1(0.05 + base_shocks)[np.newaxis, :]
    std_shocks = float(np.std(base_shocks))

    btc_crash = _generate_lognormal_monthly_returns(
        rng1, 0.07, 0.50, (1, 240), us_monthly_slice=us_crash, btc_equity_corr=0.80,
        ref_log_mean=-0.05 + float(np.mean(base_shocks)), ref_log_std=std_shocks,
    )
    btc_boom = _generate_lognormal_monthly_returns(
        rng2, 0.07, 0.50, (1, 240), us_monthly_slice=us_boom, btc_equity_corr=0.80,
        ref_log_mean=0.05 + float(np.mean(base_shocks)), ref_log_std=std_shocks,
    )
    np.testing.assert_allclose(btc_crash, btc_boom, atol=1e-12)

    # Full-sample standardization preserves 50-year cumulative BTC log-vol (~3.54) and equity correlation (~0.50).
    ret_boot, _ = generate_bootstrapped_data(1500, 50, seed=42, btc_equity_corr=0.50)
    log_w_us = np.sum(np.log1p(ret_boot[:, :, 0]), axis=1)
    log_w_btc = np.sum(np.log1p(ret_boot[:, :, 4]), axis=1)
    assert 3.30 < float(np.std(log_w_btc)) < 3.80
    assert float(np.corrcoef(log_w_us, log_w_btc)[0, 1]) > 0.40

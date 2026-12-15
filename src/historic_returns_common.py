"""Shared runtime helpers for the generated historic return modules (`historic_returns`, `historic_returns_eur`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Asset column order used by every return matrix in the simulator.
ASSET_US_STOCKS, ASSET_NON_US_STOCKS, ASSET_CASH, ASSET_GOLD, ASSET_BITCOIN = range(5)
NUM_ASSETS = 5

# Bitcoin: synthetic lognormal coupled to realized US equity log-returns.
BITCOIN_NOMINAL_MEAN = 0.07
BITCOIN_VOL = 0.50
DEFAULT_BTC_EQUITY_CORR = 0.50

# Politis-White (2004) optimal stationary bootstrap mean block length (years).
POLITIS_WHITE_BLOCK_YEARS = 5

FOREIGN_ASSET_COLS = (ASSET_US_STOCKS, ASSET_NON_US_STOCKS, ASSET_GOLD)


def _generate_lognormal_monthly_returns(
    rng: np.random.Generator,
    ann_ret: float,
    ann_vol: float,
    shape: tuple | int,
    us_monthly_slice: np.ndarray | None = None,
    btc_equity_corr: float = 0.0,
    ref_log_mean: float = 0.0,
    ref_log_std: float = 1.0,
) -> np.ndarray:
    """Generates monthly returns using a lognormal model with Ito drift correction.

    When `us_monthly_slice` and a non-zero `btc_equity_corr` are provided, couples the standard
    normal shocks to full-sample-standardized monthly US equity log-returns with correlation
    `rho = btc_equity_corr`, preserving Bitcoin's target multi-decade drift, volatility, and
    horizon-level equity correlation without secular US drift leak or look-ahead bias.
    """
    if not np.isfinite(ann_ret) or ann_ret <= -1.0:
        raise ValueError(f"ann_ret ({ann_ret}) must be greater than -1.0 and finite.")
    if not np.isfinite(ann_vol) or ann_vol < 0.0:
        raise ValueError(f"ann_vol ({ann_vol}) cannot be negative and must be finite.")
    if not np.isfinite(btc_equity_corr) or not (-1.0 <= btc_equity_corr <= 1.0):
        raise ValueError(f"btc_equity_corr ({btc_equity_corr}) must be between -1.0 and 1.0.")
    drift = np.log(1.0 + ann_ret) - 0.5 * (ann_vol ** 2)
    eps = rng.normal(0.0, 1.0, shape)
    if us_monthly_slice is not None and abs(btc_equity_corr) > 1e-12:
        us_log = np.log(np.maximum(1e-8, 1.0 + us_monthly_slice))
        z_us = (us_log - ref_log_mean) / max(1e-12, float(ref_log_std))
        z = btc_equity_corr * z_us + np.sqrt(max(0.0, 1.0 - btc_equity_corr ** 2)) * eps
    else:
        z = eps
    log_ret = (drift / 12.0) + (ann_vol / np.sqrt(12.0)) * z
    return np.exp(log_ret) - 1.0


def compute_effective_sample_size(
    total_years: int,
    duration_years: int,
    success_rate_pct: float = 50.0,
) -> dict[str, float]:
    """Computes the Bartlett/Hansen-Hodrick effective sample size N_eff = T / D for
    overlapping rolling historical cohorts, along with the 90% Wilson confidence interval
    on the cohort success rate evaluated at N_eff.
    """
    if duration_years <= 0 or total_years <= 0:
        raise ValueError("total_years and duration_years must be positive.")
    if duration_years > total_years:
        raise ValueError(f"duration_years ({duration_years}) cannot exceed total_years ({total_years}).")
    n_cohorts = max(1, total_years - duration_years + 1)
    n_eff = max(1.0, float(total_years) / float(duration_years))
    p_hat = float(np.clip(success_rate_pct / 100.0, 0.0, 1.0))
    z = 1.6448536269514722  # 90% two-sided Wilson score interval (z_0.95)
    denom = 1.0 + (z ** 2) / n_eff
    center = (p_hat + (z ** 2) / (2.0 * n_eff)) / denom
    half_width = (z * np.sqrt((p_hat * (1.0 - p_hat)) / n_eff + (z ** 2) / (4.0 * (n_eff ** 2)))) / denom
    ci_low_pct = float(np.clip((center - half_width) * 100.0, 0.0, 100.0))
    ci_high_pct = float(np.clip((center + half_width) * 100.0, 0.0, 100.0))
    return {
        "n_cohorts": float(n_cohorts),
        "n_eff": n_eff,
        "ci_low_pct": ci_low_pct,
        "ci_high_pct": ci_high_pct,
    }


def _sample_stationary_bootstrap_year_indices(
    rng: np.random.Generator,
    num_runs: int,
    duration_years: int,
    total_years: int,
    block_size_years: int,
) -> np.ndarray:
    """Samples calendar-year indices (shape `(num_runs, duration_years)`) via the Politis-Romano stationary bootstrap."""
    p_new_block = 1.0 / float(block_size_years)
    year_idx = np.zeros((num_runs, duration_years), dtype=int)
    year_idx[:, 0] = rng.integers(0, total_years, size=num_runs)
    if duration_years > 1:
        random_starts = rng.integers(0, total_years, size=(num_runs, duration_years - 1))
        jump_mask = rng.random(size=(num_runs, duration_years - 1)) < p_new_block
        for t in range(1, duration_years):
            year_idx[:, t] = np.where(
                jump_mask[:, t - 1],
                random_starts[:, t - 1],
                (year_idx[:, t - 1] + 1) % total_years,
            )
    return year_idx


@dataclass(frozen=True)
class HistoricDataset:
    """Empirical monthly asset returns and annual CPI series for one home currency."""

    years: np.ndarray
    monthly_us: np.ndarray
    monthly_non_us: np.ndarray
    monthly_cash: np.ndarray
    monthly_gold: np.ndarray
    inflation: np.ndarray
    real_appreciation: float
    ppp_param_name: str
    _us_log_mean: float = field(init=False)
    _us_log_std: float = field(init=False)

    def __post_init__(self) -> None:
        us_log = np.log1p(self.monthly_us)
        object.__setattr__(self, "_us_log_mean", float(np.mean(us_log)))
        object.__setattr__(self, "_us_log_std", float(np.std(us_log, ddof=1)))

    def _validate_ppp(self, real_fx_appreciation: float) -> float:
        if not np.isfinite(real_fx_appreciation) or real_fx_appreciation >= 1.0:
            raise ValueError(
                f"{self.ppp_param_name} ({real_fx_appreciation}) must be finite and strictly less than 1.0."
            )
        return (1.0 - real_fx_appreciation) / (1.0 - self.real_appreciation)

    def apply_fx_ppp_adjustment(self, matrix: np.ndarray, real_fx_appreciation: float | None) -> np.ndarray:
        """Adjusts foreign-priced asset sleeves in place for target real home-currency appreciation beyond PPP."""
        if real_fx_appreciation is None:
            return matrix
        ann_adj = self._validate_ppp(real_fx_appreciation)
        month_adj = ann_adj ** (1.0 / 12.0)
        if np.isclose(month_adj, 1.0, atol=1e-12):
            return matrix
        for col in FOREIGN_ASSET_COLS:
            matrix[:, :, col] = (1.0 + matrix[:, :, col]) * month_adj - 1.0
        return matrix

    def ppp_adjusted_annual_returns(self, annual_returns: np.ndarray, real_fx_appreciation: float) -> np.ndarray:
        """Annual home-currency returns of a foreign-priced sleeve under a target real appreciation beyond PPP."""
        ann_adj = self._validate_ppp(real_fx_appreciation)
        return (1.0 + np.asarray(annual_returns, dtype=float)) * ann_adj - 1.0

    def get_return_matrix(
        self,
        duration_years: int,
        seed: int = 42,
        real_fx_appreciation: float | None = None,
        btc_equity_corr: float = DEFAULT_BTC_EQUITY_CORR,
        btc_mean: float = BITCOIN_NOMINAL_MEAN,
        btc_vol: float = BITCOIN_VOL,
    ) -> np.ndarray:
        """Contiguous historical cohort return matrix of shape `(num_runs, duration_years * 12, 5)`."""
        total_years = len(self.years)
        if duration_years <= 0:
            raise ValueError(f"Duration must be a positive integer, got {duration_years}.")
        if duration_years > total_years:
            raise ValueError(f"Duration {duration_years} exceeds available historic data ({total_years} years).")
        if seed < 0:
            raise ValueError(f"seed ({seed}) must be a non-negative integer.")
        if not np.isfinite(btc_equity_corr) or not (-1.0 <= btc_equity_corr <= 1.0):
            raise ValueError(f"btc_equity_corr ({btc_equity_corr}) must be between -1.0 and 1.0.")

        num_runs = total_years - duration_years + 1
        duration_months = duration_years * 12
        matrix = np.zeros((num_runs, duration_months, NUM_ASSETS))

        for i in range(num_runs):
            a, b = i * 12, i * 12 + duration_months
            us_slice = self.monthly_us[a:b]
            matrix[i, :, ASSET_US_STOCKS] = us_slice
            matrix[i, :, ASSET_NON_US_STOCKS] = self.monthly_non_us[a:b]
            matrix[i, :, ASSET_CASH] = self.monthly_cash[a:b]
            matrix[i, :, ASSET_GOLD] = self.monthly_gold[a:b]
            rng = np.random.default_rng(np.random.SeedSequence([seed, 1, i]))
            matrix[i, :, ASSET_BITCOIN] = _generate_lognormal_monthly_returns(
                rng,
                btc_mean,
                btc_vol,
                duration_months,
                us_monthly_slice=us_slice,
                btc_equity_corr=btc_equity_corr,
                ref_log_mean=self._us_log_mean,
                ref_log_std=self._us_log_std,
            )

        return self.apply_fx_ppp_adjustment(matrix, real_fx_appreciation)

    def get_inflation_matrix(self, duration_years: int) -> np.ndarray:
        """Contiguous historical cohort annual inflation matrix of shape `(num_runs, duration_years)`."""
        total_years = len(self.inflation)
        if duration_years <= 0:
            raise ValueError(f"Duration must be a positive integer, got {duration_years}.")
        if duration_years > total_years:
            raise ValueError(f"Duration {duration_years} exceeds available historic data ({total_years} years).")

        num_runs = total_years - duration_years + 1
        matrix = np.zeros((num_runs, duration_years))
        for i in range(num_runs):
            matrix[i, :] = self.inflation[i: i + duration_years]
        return matrix

    def generate_bootstrapped_data(
        self,
        num_runs: int,
        duration_years: int,
        seed: int = 42,
        block_size_years: int = POLITIS_WHITE_BLOCK_YEARS,
        real_fx_appreciation: float | None = None,
        btc_equity_corr: float = DEFAULT_BTC_EQUITY_CORR,
        btc_mean: float = BITCOIN_NOMINAL_MEAN,
        btc_vol: float = BITCOIN_VOL,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Jointly generates Politis-Romano stationary-bootstrap return and inflation matrices."""
        total_years = len(self.years)
        if duration_years <= 0 or num_runs <= 0:
            raise ValueError(f"num_runs ({num_runs}) and duration_years ({duration_years}) must be positive integers.")
        if seed < 0:
            raise ValueError(f"seed ({seed}) must be a non-negative integer.")
        if block_size_years <= 0 or block_size_years > total_years:
            raise ValueError(f"block_size_years ({block_size_years}) must be between 1 and {total_years}.")
        if not np.isfinite(btc_equity_corr) or not (-1.0 <= btc_equity_corr <= 1.0):
            raise ValueError(f"btc_equity_corr ({btc_equity_corr}) must be between -1.0 and 1.0.")

        rng = np.random.default_rng(seed)
        duration_months = duration_years * 12
        return_matrix = np.zeros((num_runs, duration_months, NUM_ASSETS))
        year_idx = _sample_stationary_bootstrap_year_indices(
            rng, num_runs, duration_years, total_years, block_size_years
        )
        month_idx = (year_idx[:, :, None] * 12 + np.arange(12)[None, None, :]).reshape(num_runs, duration_months)

        us_sampled = self.monthly_us[month_idx]
        return_matrix[:, :, ASSET_US_STOCKS] = us_sampled
        return_matrix[:, :, ASSET_NON_US_STOCKS] = self.monthly_non_us[month_idx]
        return_matrix[:, :, ASSET_CASH] = self.monthly_cash[month_idx]
        return_matrix[:, :, ASSET_GOLD] = self.monthly_gold[month_idx]
        return_matrix[:, :, ASSET_BITCOIN] = _generate_lognormal_monthly_returns(
            rng,
            btc_mean,
            btc_vol,
            (num_runs, duration_months),
            us_monthly_slice=us_sampled,
            btc_equity_corr=btc_equity_corr,
            ref_log_mean=self._us_log_mean,
            ref_log_std=self._us_log_std,
        )

        self.apply_fx_ppp_adjustment(return_matrix, real_fx_appreciation)
        return return_matrix, self.inflation[year_idx]

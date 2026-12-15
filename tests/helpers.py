"""Shared test configuration helper for the `fi` test suite."""

from src.simulation_engine import SimConfig

_ALLOC_KEYS = (
    "alloc_us_stocks",
    "alloc_non_us_stocks",
    "alloc_chf_cash",
    "alloc_gold",
    "alloc_bitcoin",
)


def make_config(**overrides) -> SimConfig:
    """Build a deterministic 1-run, 1-year, zero-inflation `SimConfig` with minimal boilerplate.

    Defaults to 100% US stocks unless the caller specifies any `alloc_*` weight, in which case
    unspecified sleeves default to 0.0 (matching `SimConfig`).
    """
    params = dict(
        num_runs=1,
        duration_years=1,
        inflation_mean=0.0,
        inflation_std=0.0,
        start_age=40,
        dividend_yield=0.0,
    )
    if not any(k in overrides for k in _ALLOC_KEYS):
        params["alloc_us_stocks"] = 1.0
    params.update(overrides)
    return SimConfig(**params)

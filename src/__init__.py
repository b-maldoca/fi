"""Early Retirement Simulator (Zurich · Austria) - simulation engine package.

This package is decoupled from the Streamlit UI (``app.py``) so it can be driven
programmatically from the repository root with no ``sys.path`` manipulation::

    from src import SimConfig, run_simulation

    config = SimConfig(
        num_runs=100,
        duration_years=50,
        inflation_mean=0.02,
        inflation_std=0.01,
        start_age=40,
        dividend_yield=0.015,
        initial_liquid_wealth=3_000_000.0,
        alloc_us_stocks=1.0,
    )
    results = run_simulation(config, returns, inflation)

Individual submodules (``src.tax_engine``, ``src.tax_engine_at``, ``src.metrics``,
``src.historic_returns``, ``src.historic_returns_eur``, ``src.safe_spending``)
can be imported directly for specialized helpers.
"""

from .jurisdiction import COUNTRY_DEFAULTS, SUPPORTED_COUNTRIES, get_jurisdiction
from .safe_spending import SafeSpendingResult, find_highest_safe_spending
from .simulation_engine import (
    VALID_REBALANCE_STRATEGIES,
    VALID_SPENDING_STRATEGIES,
    SimConfig,
    estimate_year_0_tax_breakdown,
    estimate_year_0_taxes,
    generate_monte_carlo_inflation,
    generate_monte_carlo_returns,
    get_target_weights,
    historic_lognormal_params,
    run_simulation,
)

__all__ = [
    "SimConfig",
    "run_simulation",
    "estimate_year_0_taxes",
    "estimate_year_0_tax_breakdown",
    "get_target_weights",
    "historic_lognormal_params",
    "generate_monte_carlo_returns",
    "generate_monte_carlo_inflation",
    "VALID_SPENDING_STRATEGIES",
    "VALID_REBALANCE_STRATEGIES",
    "COUNTRY_DEFAULTS",
    "SUPPORTED_COUNTRIES",
    "get_jurisdiction",
    "SafeSpendingResult",
    "find_highest_safe_spending",
]

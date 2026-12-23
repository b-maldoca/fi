"""Austria jurisdiction inside the simulation engine (KESt on realized gains, health insurance, pension)."""

import numpy as np
import pytest

from src.historic_returns_eur import generate_bootstrapped_data
from src.jurisdiction import COUNTRY_DEFAULTS, Austria, get_jurisdiction
from src.metrics import annual_income_tax_rate
from src.simulation_engine import SimConfig, estimate_year_0_taxes, run_simulation
from src.tax_engine import calculate_income_tax
from src.tax_engine_at import HEALTH_SELF_INSURANCE_MONTHLY, HEALTH_SELF_INSURANCE_REAL_GROWTH, calculate_annual_taxes_at
from tests.helpers import make_config

HEALTH = 12 * HEALTH_SELF_INSURANCE_MONTHLY
# Real wage growth of the self-insurance contribution from Year 1 on (Year 0 pays today's rate).
WAGE = 1.0 + HEALTH_SELF_INSURANCE_REAL_GROWTH


def _config(**overrides) -> SimConfig:
    defaults = dict(
        country="AT",
        initial_liquid_wealth=1_000_000.0,
        annual_base_expenses=40_000.0,
        rebalance_strategy="Never",
        enable_smart_selling=False,
    )
    return make_config(**(defaults | overrides))


def _zero_inflation(cfg):
    return np.zeros((cfg.num_runs, cfg.duration_years))


def test_country_defaults_resolved_for_austria():
    cfg = _config()
    assert cfg.bracket_indexation == pytest.approx(2.0 / 3.0)
    assert cfg.cash_rate == COUNTRY_DEFAULTS["AT"].cash_rate == 0.02
    assert isinstance(get_jurisdiction("AT"), Austria)
    assert COUNTRY_DEFAULTS["AT"].pension_payments_per_year == 14
    assert cfg.health_insurance_real_growth == HEALTH_SELF_INSURANCE_REAL_GROWTH == pytest.approx(0.007)
    # Explicit values still win.
    assert _config(bracket_indexation=1.0, cash_rate=0.0).bracket_indexation == 1.0


def test_zero_returns_only_health_self_insurance():
    cfg = _config(duration_years=3)
    history = run_simulation(cfg, np.zeros((1, 36, 5)), _zero_inflation(cfg))
    expected = HEALTH * WAGE ** np.arange(3)
    np.testing.assert_allclose(history["taxes_paid"][:, 0], expected)
    np.testing.assert_allclose(history["tax_components"]["health_insurance"][:, 0], expected)
    np.testing.assert_allclose(history["tax_components"]["kest"][:, 0], 0.0)
    np.testing.assert_allclose(history["realized_gains"], 0.0, atol=1e-9)
    assert history["initial_net_worth_after_tax"] == history["initial_net_worth"]
    # Regression: Day-0 watermark must stay exact even when Cash Tent weight rescaling differs by 1 ULP.
    tent_cfg = _config(
        initial_liquid_wealth=3_250_000.0,
        alloc_us_stocks=0.50,
        alloc_non_us_stocks=0.30,
        alloc_chf_cash=0.10,
        alloc_gold=0.03,
        alloc_bitcoin=0.07,
        rebalance_strategy="Cash Tent",
        annual_base_expenses=85_000.0,
        dividend_yield=0.015,
    )
    tent_hist = run_simulation(tent_cfg, np.zeros((1, 12, 5)), _zero_inflation(tent_cfg))
    assert tent_hist["initial_net_worth_after_tax"] == tent_hist["initial_net_worth"]


def test_outflow_sale_pays_tax_on_its_own_gains():
    returns = np.zeros((1, 12, 5))
    returns[0, 0, 0] = 1.0  # US doubles: every euro sold carries 50 cents of gain
    cfg = _config(annual_base_expenses=80_000.0)
    history = run_simulation(cfg, returns, _zero_inflation(cfg))

    sale = history["expenses_paid"][0, 0] + history["taxes_paid"][0, 0]
    realized = history["realized_gains"][0, 0]
    assert realized == pytest.approx(0.5 * sale)
    expected_tax = calculate_annual_taxes_at(0.0, 0.0, realized, 0.0)["total"] + HEALTH
    assert history["taxes_paid"][0, 0] == pytest.approx(expected_tax, rel=1e-9)
    assert history["liquid_assets_by_class"][0, 0, 2] == pytest.approx(0.0, abs=1e-6)


def test_large_sale_falls_back_to_flat_kest():
    returns = np.zeros((1, 12, 5))
    returns[0, 0, 0] = 1.0
    cfg = _config(annual_base_expenses=600_000.0)
    history = run_simulation(cfg, returns, _zero_inflation(cfg))
    realized = history["realized_gains"][0, 0]
    assert history["tax_components"]["kest"][0, 0] == pytest.approx(0.275 * realized, rel=1e-9)
    assert history["tax_components"]["income_tax"][0, 0] == pytest.approx(0.0)
    assert history["tax_details"]["taxable_income"][0, 0] == pytest.approx(realized, rel=1e-9)
    assert annual_income_tax_rate(history)[0, 0] == pytest.approx(27.5, rel=1e-9)


def test_year_end_rebalance_gains_are_taxed_next_year():
    returns = np.zeros((1, 24, 5))
    returns[0, 0, 0] = 1.0  # year 0, month 0: US 500k -> 1M (basis 500k); cash stays 500k
    cfg = _config(duration_years=2, alloc_us_stocks=0.5, alloc_chf_cash=0.5, rebalance_strategy="Yearly")
    history = run_simulation(cfg, returns, _zero_inflation(cfg))

    s0 = history["expenses_paid"][0, 0] + history["taxes_paid"][0, 0]
    eoy_gain = 125_000.0 + s0 / 4.0

    assert history["realized_gains"][0, 0] == pytest.approx(eoy_gain)
    assert history["taxes_paid"][0, 0] == pytest.approx(HEALTH, rel=1e-9)
    assert history["taxes_paid"][1, 0] == pytest.approx(
        calculate_annual_taxes_at(0.0, 0.0, eoy_gain, 0.0)["total"] + HEALTH * WAGE, rel=1e-9
    )


def test_outflow_paid_from_cash_before_year_end_rebalance():
    """With a year-end rebalance following, the outflow must be paid from cash (e.g. the pension
    credited during the year) instead of selling appreciated holdings and buying them back."""
    returns = np.zeros((1, 24, 5))
    returns[0, 0, 0] = 1.0
    cfg = _config(
        duration_years=2,
        start_age=65,
        monthly_ahv_pension=2_000.0,
        annual_base_expenses=10_000.0,
        alloc_us_stocks=1.0,
        rebalance_strategy="Yearly",
    )
    history = run_simulation(cfg, returns, _zero_inflation(cfg))
    pension_tax = calculate_annual_taxes_at(28_000.0, 0.0, 0.0, 0.0)["total"]
    np.testing.assert_allclose(history["tax_components"]["kest"][:, 0], 0.0, atol=1e-9)
    assert history["realized_gains"][0, 0] == pytest.approx(0.0, abs=1e-6)
    assert history["taxes_paid"][0, 0] == pytest.approx(pension_tax)
    assert history["liquid_assets_by_class"][0, 0, 2] == pytest.approx(0.0, abs=1e-6)
    assert history["liquid_assets"][0, 0] == pytest.approx(2_000_000.0 + 28_000.0 - 10_000.0 - pension_tax)

    never = run_simulation(_config(**(cfg.__dict__ | {"rebalance_strategy": "Never"})), returns, _zero_inflation(cfg))
    assert never["liquid_assets_by_class"][0, 0, 2] > 0.0


def test_switzerland_keeps_proportional_selling_before_year_end_rebalance():
    """Cash-first before a year-end rebalance is capital-gains-jurisdiction-only: Switzerland still
    sells proportionally before rebalancing (while reaching the same post-rebalance target weights)."""
    returns = np.zeros((1, 12, 5))
    returns[0, 0, 0] = 1.0  # US doubles: basis / value = 0.5

    # Pure equity + 26k AHV pension (13x 2k) + 10k expenses under Yearly rebalancing: cash-first would pay
    # the entire outflow from pension cash (0 realized gain, as in Austria), whereas Switzerland
    # sells proportionally across US (2M) and cash (26k), realizing the exact proportional gain.
    cfg = make_config(
        country="CH",
        start_age=65,
        initial_liquid_wealth=1_000_000.0,
        alloc_us_stocks=1.0,
        annual_base_expenses=10_000.0,
        monthly_ahv_pension=2_000.0,
        rebalance_strategy="Yearly",
        enable_smart_selling=False,
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
    )
    h = run_simulation(cfg, returns, np.zeros((1, 1)))
    outflow = 10_000.0 + float(calculate_income_tax(26_000.0, 0.0, 0.0))
    expected_realized = 0.5 * outflow * (2_000_000.0 / 2_026_000.0)
    assert h["realized_gains"][0, 0] == pytest.approx(expected_realized)
    assert h["liquid_assets"][0, 0] == pytest.approx(2_026_000.0 - outflow)
    assert h["liquid_assets_by_class"][0, 0, 2] == pytest.approx(0.0)


def test_rebalancing_costs_tax_in_austria_but_not_in_switzerland():
    rng = np.random.default_rng(5)
    returns = rng.normal(0.008, 0.04, size=(20, 10 * 12, 5))
    returns[:, :, 2] = 0.0
    common = dict(num_runs=20, duration_years=10, alloc_us_stocks=0.6, alloc_gold=0.2, alloc_chf_cash=0.2)
    zeros = np.zeros((20, 10))

    at_monthly = run_simulation(_config(**common, rebalance_strategy="Monthly"), returns, zeros)
    at_never = run_simulation(_config(**common, rebalance_strategy="Never"), returns, zeros)
    assert at_monthly["tax_components"]["kest"].sum() + at_monthly["tax_components"]["income_tax"].sum() > (
        at_never["tax_components"]["kest"].sum() + at_never["tax_components"]["income_tax"].sum()
    )

    # In Switzerland, monthly rebalancing realizes substantial gains with zero capital-gains or income tax.
    ch_monthly = run_simulation(_config(country="CH", **common, rebalance_strategy="Monthly"), returns, zeros)
    assert ch_monthly["realized_gains"].sum() > 0.0
    assert "kest" not in ch_monthly["tax_components"]
    np.testing.assert_array_equal(ch_monthly["tax_components"]["income_tax"], 0.0)


def test_state_pension_taxed_and_replaces_self_insurance():
    cfg = _config(start_age=65, monthly_ahv_pension=2_000.0, annual_base_expenses=0.0)
    history = run_simulation(cfg, np.zeros((1, 12, 5)), _zero_inflation(cfg))
    assert history["income_ahv"][0, 0] == pytest.approx(28_000.0)  # 14 payments
    expected = calculate_annual_taxes_at(28_000.0, 0.0, 0.0, 0.0)
    assert history["taxes_paid"][0, 0] == pytest.approx(expected["total"])
    assert history["tax_components"]["health_insurance"][0, 0] == pytest.approx(0.06 * 28_000.0)
    assert history["liquid_assets"][0, 0] == pytest.approx(1_000_000.0 + 28_000.0 - expected["total"], abs=1e-6)


def test_self_insurance_continues_without_pension():
    cfg = _config(start_age=70, monthly_ahv_pension=0.0, annual_base_expenses=0.0)
    history = run_simulation(cfg, np.zeros((1, 12, 5)), _zero_inflation(cfg))
    assert history["taxes_paid"][0, 0] == pytest.approx(HEALTH)


@pytest.mark.parametrize("real_growth", [0.0, 0.01])
def test_health_insurance_follows_cpi_times_real_wage_growth(real_growth):
    cfg = _config(duration_years=3, annual_base_expenses=0.0, health_insurance_real_growth=real_growth)
    inflation = np.full((1, 3), 0.10)
    history = run_simulation(cfg, np.zeros((1, 36, 5)), inflation)
    expected = HEALTH * (1.10 ** np.arange(1, 4)) * ((1.0 + real_growth) ** np.arange(3))
    np.testing.assert_allclose(history["tax_components"]["health_insurance"][:, 0], expected)


def test_year_0_estimate_austria():
    cfg = _config(dividend_yield=0.02, alloc_us_stocks=0.8, alloc_chf_cash=0.2, cash_rate=0.02)
    expected = calculate_annual_taxes_at(0.0, 800_000.0 * 0.02, 0.0, 200_000.0 * 0.02)["total"] + HEALTH
    assert estimate_year_0_taxes(cfg) == pytest.approx(expected)


def test_watermark_deducts_latent_kest():
    jur = Austria()
    latent = jur.latent_tax(_config(), np.zeros(2), [], 41, np.ones(2), np.array([100_000.0, -50_000.0]))
    np.testing.assert_allclose(latent, [27_500.0, 0.0])


def test_bracket_indexation_applied_to_austrian_taxes():
    jur = Austria()
    f = np.array([1.0, 1.25])
    taxes = jur.assess_annual_taxes(
        _config(monthly_ahv_pension=2_500.0),
        current_age=70,
        total_liquid_end=np.zeros(2),
        current_expenses=np.zeros(2),
        dividends=np.zeros(2),
        interest=np.zeros(2),
        annual_pension=np.array([30_000.0, 37_500.0]),
        bracket_factors=f,
        realized_gains=np.zeros(2),
        inflation_factors=np.ones(2),
    )
    assert taxes.total[1] == pytest.approx(1.25 * taxes.total[0])


def test_full_horizon_austria_runs_with_eur_data():
    cfg = _config(
        num_runs=200,
        duration_years=40,
        alloc_us_stocks=0.5,
        alloc_non_us_stocks=0.3,
        alloc_chf_cash=0.1,
        alloc_gold=0.05,
        alloc_bitcoin=0.05,
        dividend_yield=0.02,
        annual_base_expenses=45_000.0,
        monthly_ahv_pension=2_000.0,
        rebalance_strategy="Cash Tent",
        spending_strategy="Vanguard Dynamic",
        enable_smart_selling=True,
    )
    returns, inflation = generate_bootstrapped_data(200, 40, seed=1, real_eur_appreciation=0.0)
    history = run_simulation(cfg, returns, inflation)
    assert np.all(np.isfinite(history["net_worth"]))
    assert set(history["tax_components"]) == {"income_tax", "kest", "health_insurance"}
    np.testing.assert_allclose(sum(history["tax_components"].values()), history["taxes_paid"], rtol=1e-12)
    assert np.all(history["taxes_paid"] >= 0.0)


def test_outflow_sale_loss_offset_converges_without_oscillation():
    """With holdings far below cost basis (gain_fraction << -1) and carried gains > 0, the bracketed
    solver must converge cleanly to zero unrequested cash residual instead of Picard-oscillating."""
    returns = np.zeros((1, 24, 5))
    returns[0, 0, 0] = 4.0
    returns[0, 12, :] = -0.92

    cfg = _config(
        duration_years=2,
        alloc_us_stocks=0.5,
        alloc_non_us_stocks=0.5,
        annual_base_expenses=5_000.0,
        rebalance_strategy="Yearly",
        enable_smart_selling=True,
    )
    history = run_simulation(cfg, returns, _zero_inflation(cfg))
    assert history["liquid_assets_by_class"][1, 0, 2] == pytest.approx(0.0, abs=1e-8)

    pre_sale_y1 = 0.08 * history["net_worth"][0, 0]
    sale_y1 = history["expenses_paid"][1, 0] + history["taxes_paid"][1, 0]
    assert history["net_worth"][1, 0] == pytest.approx(pre_sale_y1 - sale_y1, rel=1e-10)


def test_watermark_includes_unassessed_realized_gains_from_rebalancing():
    returns = np.zeros((1, 24, 5))
    returns[0, 0, 0] = 0.20
    common = dict(
        duration_years=2,
        alloc_us_stocks=0.5,
        alloc_chf_cash=0.5,
        annual_base_expenses=85_000.0,
        enable_smart_selling=False,
    )
    zeros = np.zeros((1, 2))
    h_yearly = run_simulation(_config(**common, rebalance_strategy="Yearly"), returns, zeros)
    h_never = run_simulation(_config(**common, rebalance_strategy="Never"), returns, zeros)
    assert h_never["below_watermark"][1, 0]
    assert h_yearly["below_watermark"][1, 0]


def test_dividends_are_distributed_and_fund_the_outflow():
    returns = np.zeros((1, 12, 5))
    returns[0, 0, 0] = 1.0
    cfg = _config(dividend_yield=0.05, annual_base_expenses=50_000.0)
    history = run_simulation(cfg, returns, _zero_inflation(cfg))

    dividends = history["income_dividends"][0, 0]
    assert dividends == pytest.approx(100_000.0)
    assert history["realized_gains"][0, 0] == pytest.approx(0.0, abs=1e-6)
    expected_tax = calculate_annual_taxes_at(0.0, dividends, 0.0, 0.0)["total"] + HEALTH
    assert history["taxes_paid"][0, 0] == pytest.approx(expected_tax)
    assert history["liquid_assets_by_class"][0, 0, 0] == pytest.approx(1_900_000.0)
    assert history["cost_basis_by_class"][0, 0, 0] == pytest.approx(1_000_000.0)
    assert history["liquid_assets_by_class"][0, 0, 2] == pytest.approx(100_000.0 - 50_000.0 - expected_tax)
    np.testing.assert_allclose(sum(history["tax_components"].values()), history["taxes_paid"])


def test_dividends_partly_cover_the_outflow_and_the_rest_is_sold():
    returns = np.zeros((1, 12, 5))
    returns[0, 0, 0] = 1.0
    cfg = _config(dividend_yield=0.01, annual_base_expenses=80_000.0)
    history = run_simulation(cfg, returns, _zero_inflation(cfg))
    sale = history["expenses_paid"][0, 0] + history["taxes_paid"][0, 0] - 20_000.0
    assert history["realized_gains"][0, 0] == pytest.approx((1.0 - 1_000_000.0 / 1_980_000.0) * sale)
    assert history["liquid_assets"][0, 0] == pytest.approx(
        2_000_000.0 - history["expenses_paid"][0, 0] - history["taxes_paid"][0, 0]
    )


def test_outflow_solver_converges_cleanly_across_gains_losses_and_high_outflows():
    """Illinois regula-falsi solves S = expenses + taxes(gain(S)) accurately at zero cash and steep losses."""
    returns = np.zeros((3, 12, 5))
    returns[0, 0, 0], returns[1, 0, 0], returns[2, 0, 0] = 1.0, 0.0, 9.0
    cfg = _config(num_runs=3, initial_liquid_wealth=2_000_000.0, annual_base_expenses=1_200_000.0)
    history = run_simulation(cfg, returns, np.zeros((3, 1)))
    start_after_returns = np.array([4_000_000.0, 2_000_000.0, 20_000_000.0])
    for i in range(3):
        expected_nw = start_after_returns[i] - history["expenses_paid"][0, i] - history["taxes_paid"][0, i]
        assert history["liquid_assets"][0, i] == pytest.approx(expected_nw, rel=1e-12, abs=1e-8)
        assert history["liquid_assets_by_class"][0, i, 2] == 0.0
        expected_tax = calculate_annual_taxes_at(0.0, 0.0, float(history["realized_gains"][0, i]), 0.0)["total"] + HEALTH
        assert history["taxes_paid"][0, i] == pytest.approx(expected_tax, rel=1e-12, abs=1e-9)

    # Steep capital-loss offset at 0% cash landing strictly inside the sloped partial-offset regime.
    loss_returns = np.zeros((1, 12, 5))
    loss_returns[0, 0, 0] = -0.85
    loss_cfg = _config(initial_liquid_wealth=50_000_000.0, annual_base_expenses=790_000.0, dividend_yield=0.10)
    loss_hist = run_simulation(loss_cfg, loss_returns, np.zeros((1, 1)))
    assert loss_hist["realized_gains"][0, 0] < -100_000.0
    assert 0.0 < loss_hist["tax_components"]["kest"][0, 0] < 0.275 * loss_hist["income_dividends"][0, 0]
    assert loss_hist["liquid_assets_by_class"][0, 0, 2] == 0.0
    expected_loss_tax = (
        calculate_annual_taxes_at(0.0, float(loss_hist["income_dividends"][0, 0]), float(loss_hist["realized_gains"][0, 0]), 0.0)["total"]
        + HEALTH
    )
    assert loss_hist["taxes_paid"][0, 0] == pytest.approx(expected_loss_tax, rel=1e-12, abs=1e-8)
    assert loss_hist["liquid_assets"][0, 0] == pytest.approx(
        7_500_000.0 - loss_hist["expenses_paid"][0, 0] - loss_hist["taxes_paid"][0, 0], rel=1e-12, abs=1e-7
    )

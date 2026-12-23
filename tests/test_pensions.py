"""Unit tests for Swiss pension liquidations, AHV, after-tax watermark, and cash interest taxes."""

import numpy as np
import pytest

from src.jurisdiction import Switzerland
from src.simulation_engine import estimate_year_0_taxes, run_simulation
from src.tax_engine import (
    calculate_ahv_non_worker,
    calculate_capital_withdrawal_tax,
    calculate_income_tax,
    calculate_wealth_tax,
)
from tests.helpers import make_config


def test_capital_withdrawal_tax_deducted_before_year_1_growth():
    """Pillar 2 capital withdrawal tax is deducted at start of Year 1 (age 65), not at year end."""
    cfg = make_config(
        duration_years=2,
        start_age=64,
        initial_liquid_wealth=0.0,
        initial_pillar_2=500_000.0,
        rebalance_strategy="Never",
        annual_base_expenses=0.0,
        monthly_ahv_pension=0.0,
        cantonal_multiplier=1.0,
        municipal_multiplier=1.19,
    )
    history = run_simulation(cfg, np.full((1, 24, 5), 0.10))

    # Year 0 (age 64): Pillar 2 grows 1.10^12; Year 0 owes only minimum AHV (568.05 CHF) into negative cash.
    p2_at_65 = 500_000.0 * (1.10**12)
    cap_tax = float(calculate_capital_withdrawal_tax(p2_at_65, 1.0, 1.19))
    # Start of Year 1: net payout repays Year-0 AHV debt (-568.05), remainder invests in US stocks and grows 1.10^12.
    y1_pre_tax = (p2_at_65 - cap_tax - 568.05) * (1.10**12)
    y1_wealth_tax = float(calculate_wealth_tax(y1_pre_tax, 1.0, 1.19))
    assert history["liquid_assets"][1, 0] == pytest.approx(y1_pre_tax - y1_wealth_tax, rel=1e-9)
    # If tax had been deferred to year-end, the balance would be ~260k higher.
    assert history["liquid_assets"][1, 0] < (p2_at_65 - 568.05) * (1.10**12) - cap_tax - y1_wealth_tax


def test_staggered_pillar_3a_from_age_60():
    cfg = make_config(
        duration_years=4,
        start_age=60,
        initial_liquid_wealth=100_000.0,
        initial_pillar_3a_accounts=[20_000.0, 20_000.0, 20_000.0],
        alloc_us_stocks=0.5,
        alloc_non_us_stocks=0.5,
        rebalance_strategy="Never",
        annual_base_expenses=0.0,
    )
    history = run_simulation(cfg, np.zeros((1, 48, 5)))
    np.testing.assert_allclose(history["pillar_3a"][:, 0], [40_000.0, 20_000.0, 0.0, 0.0])


def test_staggered_pillar_3a_from_age_62_liquidates_one_per_year_with_exact_taxes():
    cfg = make_config(
        duration_years=3,
        start_age=62,
        initial_liquid_wealth=0.0,
        initial_pillar_3a_accounts=[50_000.0, 50_000.0, 50_000.0],
        rebalance_strategy="Never",
        annual_base_expenses=0.0,
        cantonal_multiplier=1.0,
        municipal_multiplier=1.19,
    )
    history = run_simulation(cfg, np.zeros((1, 36, 5)))
    np.testing.assert_allclose(history["pillar_3a"][:, 0], [100_000.0, 50_000.0, 0.0])

    cwt_50k = float(calculate_capital_withdrawal_tax(50_000.0, 1.0, 1.19))
    # Year 0 (age 62): wealth ~47.7k (< 81k wealth-tax threshold) -> capital withdrawal tax + min AHV (568.05).
    assert history["taxes_paid"][0, 0] == pytest.approx(cwt_50k + 568.05)
    # Year 1 (age 63): second 50k payout brings liquid wealth above 81k -> cwt + min AHV + wealth tax.
    y1_wealth = float(history["liquid_assets"][0, 0]) + 50_000.0 - cwt_50k
    expected_y1_tax = cwt_50k + 568.05 + float(calculate_wealth_tax(y1_wealth, 1.0, 1.19))
    assert history["taxes_paid"][1, 0] == pytest.approx(expected_y1_tax)


def test_ahv_pension_adjusted_for_pre_65_inflation():
    # bracket_indexation=0 keeps min AHV at 568.05 CHF so the exact debt/pension cash flow is hand-checkable.
    cfg = make_config(
        duration_years=3,
        inflation_mean=0.05,
        start_age=63,
        initial_liquid_wealth=0.001,
        alloc_chf_cash=1.0,
        rebalance_strategy="Never",
        annual_base_expenses=0.0,
        monthly_ahv_pension=1_000.0,
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
        bracket_indexation=0.0,
    )
    history = run_simulation(cfg, np.zeros((1, 36, 5)), np.full((1, 3), 0.05))

    cash_y0, cash_y1, cash_y2 = history["liquid_assets_by_class"][:, 0, 2]
    assert cash_y0 == pytest.approx(-568.049)
    assert cash_y1 == pytest.approx(-568.049 * 1.05 - 568.05)
    # Year 2 (age 65): 1 month debt penalty, then 13 monthly payments (incl. 13th AHV) inflated by 1.05^3.
    expected_y2 = cash_y1 * (1.05 ** (1.0 / 12.0)) + 13.0 * 1_000.0 * (1.05**3)
    assert cash_y2 == pytest.approx(expected_y2)


def test_deferred_withdrawal_tax_mirrors_liquidation_schedule():
    ch = Switzerland()
    cfg = make_config(annual_base_expenses=1.0)
    p2 = np.array([450_000.0])
    p3a = [np.array([20_000.0]) for _ in range(5)]
    ones = np.ones(1)

    def tax(x: float) -> float:
        return float(calculate_capital_withdrawal_tax(x, cfg.cantonal_multiplier, cfg.municipal_multiplier))

    # From 40: one 3a per year at 60..64, Pillar 2 alone at 65.
    assert ch.latent_tax(cfg, p2, p3a, 40, ones)[0] == pytest.approx(5 * tax(20_000) + tax(450_000))
    # From 63: accounts 0 and 1 at 63/64, remaining three bunched with Pillar 2 at 65.
    assert ch.latent_tax(cfg, p2, p3a, 63, ones)[0] == pytest.approx(2 * tax(20_000) + tax(450_000 + 3 * 20_000))
    # From 65: everything in one event.
    got = ch.latent_tax(cfg, p2, p3a, 65, ones)[0]
    assert got == pytest.approx(tax(550_000))
    # Homogeneity under bracket scaling.
    assert ch.latent_tax(cfg, 2 * p2, [2 * a for a in p3a], 65, 2 * ones)[0] == pytest.approx(2 * got)
    # Empty pensions owe nothing.
    assert ch.latent_tax(cfg, np.zeros(1), [np.zeros(1)], 50, ones)[0] == 0.0


def test_watermark_is_net_of_capital_withdrawal_tax():
    """Paying Pillar 2 capital withdrawal tax at 65 must not itself push a growing run below the watermark."""
    cfg = make_config(
        duration_years=3,
        start_age=64,
        initial_liquid_wealth=100_000.0,
        initial_pillar_2=1_000_000.0,
        alloc_us_stocks=0.9,
        alloc_chf_cash=0.1,
        rebalance_strategy="Yearly",
        annual_base_expenses=1_000.0,
        spending_strategy="Static",
    )
    h = run_simulation(cfg, np.full((1, 36, 5), 0.0025), np.zeros((1, 3)))

    assert h["initial_net_worth_after_tax"] < h["initial_net_worth"]
    assert h["net_worth"][1, 0] < h["initial_net_worth"]
    assert h["net_worth"][1, 0] > h["initial_net_worth_after_tax"]
    assert not h["below_watermark"][1, 0]


def test_watermark_without_pensions_is_unchanged():
    cfg = make_config(duration_years=2, start_age=50, initial_liquid_wealth=1_000_000.0, annual_base_expenses=10_000.0)
    h = run_simulation(cfg, np.zeros((1, 24, 5)), np.zeros((1, 2)))
    assert h["initial_net_worth_after_tax"] == h["initial_net_worth"]
    assert h["below_watermark"][:, 0].tolist() == [False, True]


def test_ahv_non_worker_contribution_is_deducted_from_taxable_income():
    """Mandatory AHV/IV/EO non-worker contributions are deductible (Art. 33 Abs. 1 lit. d DBG / § 31 StG ZH)."""
    cfg = make_config(
        start_age=45,
        dividend_yield=0.04,
        initial_liquid_wealth=3_000_000.0,
        annual_base_expenses=80_000.0,
        us_dividend_withholding_rate=0.0,
    )
    h = run_simulation(cfg, np.zeros((1, 12, 5)), np.zeros((1, 1)))

    taxable_wealth = 3_000_000.0 - 80_000.0
    ahv_contrib = float(calculate_ahv_non_worker(taxable_wealth))
    wealth_tax = float(calculate_wealth_tax(taxable_wealth, cfg.cantonal_multiplier, cfg.municipal_multiplier))
    gross_income = 3_000_000.0 * 0.04
    expected_income_tax = float(
        calculate_income_tax(gross_income - ahv_contrib, cfg.cantonal_multiplier, cfg.municipal_multiplier)
    )
    unreduced_income_tax = float(
        calculate_income_tax(gross_income, cfg.cantonal_multiplier, cfg.municipal_multiplier)
    )

    assert expected_income_tax < unreduced_income_tax
    assert h["taxes_paid"][0, 0] == pytest.approx(expected_income_tax + wealth_tax + ahv_contrib)
    assert estimate_year_0_taxes(cfg) == pytest.approx(expected_income_tax + wealth_tax + ahv_contrib)

    # When AHV contribution exceeds dividends, taxable income clamps at 0.0.
    cfg_low_div = make_config(
        start_age=45,
        dividend_yield=0.001,
        initial_liquid_wealth=3_000_000.0,
        annual_base_expenses=80_000.0,
        us_dividend_withholding_rate=0.0,
    )
    h_low = run_simulation(cfg_low_div, np.zeros((1, 12, 5)), np.zeros((1, 1)))
    assert h_low["taxes_paid"][0, 0] == pytest.approx(wealth_tax + ahv_contrib)
    assert estimate_year_0_taxes(cfg_low_div) == pytest.approx(wealth_tax + ahv_contrib)


def test_pension_liquidation_repays_negative_cash_debt_first():
    cfg = make_config(
        duration_years=3,
        start_age=64,
        initial_liquid_wealth=20_000.0,
        initial_pillar_2=500_000.0,
        alloc_us_stocks=0.80,
        alloc_chf_cash=0.20,
        rebalance_strategy="Yearly",
        enable_smart_selling=True,
        annual_base_expenses=80_000.0,
    )
    h = run_simulation(cfg, np.zeros((1, 36, 5)), np.zeros((1, 3)))
    assert h["liquid_assets"][0, 0] < 0.0
    assert h["unfunded_deficit"][0, 0] > 0.0
    assert h["liquid_assets"][1, 0] > 300_000.0
    assert h["liquid_assets_by_class"][1, 0, 2] >= 0.0
    assert h["liquid_assets_by_class"][1, 0, 0] <= h["liquid_assets"][1, 0] + 1e-6


def test_day_1_pension_liquidation_uses_unindexed_year_0_brackets():
    cfg = make_config(
        inflation_mean=0.10,
        start_age=65,
        initial_liquid_wealth=0.0,
        initial_pillar_2=500_000.0,
        alloc_chf_cash=1.0,
        annual_base_expenses=0.0,
        bracket_indexation=1.0,
    )
    h = run_simulation(cfg, np.zeros((1, 12, 5)), np.full((1, 1), 0.20))
    expected_cap_tax = float(
        calculate_capital_withdrawal_tax(500_000.0, cfg.cantonal_multiplier, cfg.municipal_multiplier)
    )
    assert h["initial_net_worth_after_tax"] == pytest.approx(500_000.0 - expected_cap_tax)
    assert h["net_worth"][0, 0] + h["taxes_paid"][0, 0] == pytest.approx(500_000.0)


def test_taxable_cash_interest_tracks_realized_return_and_floors_negative_rates():
    cfg = make_config(
        start_age=65,
        alloc_chf_cash=1.0,
        initial_liquid_wealth=1_000_000.0,
        annual_base_expenses=0.0,
        rebalance_strategy="Never",
    )
    ret_zero = np.zeros((1, 12, 5))
    ret_pos = np.zeros((1, 12, 5))
    ret_pos[:, :, 2] = (1.03) ** (1.0 / 12.0) - 1.0  # +3%/yr cash return
    ret_neg = np.zeros((1, 12, 5))
    ret_neg[:, :, 2] = (0.98) ** (1.0 / 12.0) - 1.0  # -2%/yr cash return

    h_zero = run_simulation(cfg, ret_zero)
    h_pos = run_simulation(cfg, ret_pos)
    h_neg = run_simulation(cfg, ret_neg)

    assert h_zero["income_interest"][0, 0] == 0.0
    assert h_zero["tax_components"]["income_tax"][0, 0] == 0.0

    # Positive cash return: interest = year-end cash (1.03M) * 3%, taxed at exact Zurich tariff.
    expected_interest = 1_030_000.0 * 0.03
    assert h_pos["income_interest"][0, 0] == pytest.approx(expected_interest)
    assert h_pos["tax_components"]["income_tax"][0, 0] == pytest.approx(float(calculate_income_tax(expected_interest)))

    # Negative cash return: taxable interest is floored at 0 (never offsets other taxable income).
    assert h_neg["income_interest"][0, 0] == 0.0
    assert h_neg["tax_components"]["income_tax"][0, 0] == 0.0
    cfg_pension = make_config(
        start_age=65,
        alloc_chf_cash=1.0,
        initial_liquid_wealth=1_000_000.0,
        annual_base_expenses=0.0,
        monthly_ahv_pension=3_000.0,
        rebalance_strategy="Never",
    )
    h_neg_pension = run_simulation(cfg_pension, ret_neg)
    assert h_neg_pension["income_interest"][0, 0] == 0.0
    assert h_neg_pension["tax_components"]["income_tax"][0, 0] == pytest.approx(float(calculate_income_tax(39_000.0)))


def test_ahv_claiming_age_early_and_deferred_in_simulation():
    common = dict(
        duration_years=9,
        start_age=62,
        initial_liquid_wealth=500_000.0,
        alloc_chf_cash=1.0,
        rebalance_strategy="Never",
        annual_base_expenses=0.0,
        monthly_ahv_pension=2_000.0,
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
    )
    zeros = np.zeros((1, 9 * 12, 5))
    zero_inf = np.zeros((1, 9))

    h_early = run_simulation(make_config(**common, ahv_claiming_age=63), zeros, zero_inf)
    h_defer = run_simulation(make_config(**common, ahv_claiming_age=70), zeros, zero_inf)

    # Ages 62..70 -> indices 0..8. Early (63): starts at idx 1 with 13 * 2000 * 0.864.
    assert h_early["income_ahv"][0, 0] == 0.0
    assert h_early["income_ahv"][1, 0] == pytest.approx(13.0 * 2_000.0 * 0.864)
    # Non-worker AHV still owed at ages 62, 63, 64 (indices 0, 1, 2) and stops at age 65 (idx 3).
    assert np.all(h_early["tax_components"]["ahv_contributions"][:3, 0] > 0.0)
    assert np.all(h_early["tax_components"]["ahv_contributions"][3:, 0] == 0.0)

    # Deferred (70): 0 pension at ages 62..69 (indices 0..7), starts at age 70 (idx 8) with 13 * 2000 * 1.315.
    assert np.all(h_defer["income_ahv"][:8, 0] == 0.0)
    assert h_defer["income_ahv"][8, 0] == pytest.approx(13.0 * 2_000.0 * 1.315)
    # Non-worker AHV still ends at statutory reference age 65 (idx 3), not at claiming age 70.
    assert np.all(h_defer["tax_components"]["ahv_contributions"][:3, 0] > 0.0)
    assert np.all(h_defer["tax_components"]["ahv_contributions"][3:, 0] == 0.0)


def test_annual_fee_rate_applies_to_non_cash_and_pensions_only():
    cfg_fee = make_config(
        start_age=65,
        initial_liquid_wealth=1_000_000.0,
        initial_pillar_2=0.0,
        initial_pillar_3a_accounts=[],
        alloc_us_stocks=0.6,
        alloc_chf_cash=0.4,
        rebalance_strategy="Never",
        annual_base_expenses=0.0,
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
        annual_fee_rate=0.01,
    )
    h = run_simulation(cfg_fee, np.zeros((1, 12, 5)), np.zeros((1, 1)))
    # 600k US stocks lose 1% (6,000); 400k cash is untouched.
    assert h["liquid_assets_by_class"][0, 0, 0] == pytest.approx(594_000.0)
    assert h["liquid_assets_by_class"][0, 0, 2] == pytest.approx(400_000.0)
    assert h["fees_paid"][0, 0] == pytest.approx(6_000.0)

    # Locked Pillar 2 & 3a also incur TER, while Austria cost basis stays untouched by internal TER.
    cfg_p = make_config(
        start_age=50,
        initial_liquid_wealth=0.0,
        initial_pillar_2=200_000.0,
        initial_pillar_3a_accounts=[50_000.0],
        alloc_us_stocks=1.0,
        rebalance_strategy="Never",
        annual_base_expenses=0.0,
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
        annual_fee_rate=0.005,
    )
    hp = run_simulation(cfg_p, np.zeros((1, 12, 5)), np.zeros((1, 1)))
    assert hp["pillar_2"][0, 0] == pytest.approx(199_000.0)
    assert hp["pillar_3a"][0, 0] == pytest.approx(49_750.0)
    assert hp["fees_paid"][0, 0] == pytest.approx(1_250.0)

    cfg_at = make_config(
        country="AT",
        start_age=65,
        initial_liquid_wealth=1_000_000.0,
        alloc_us_stocks=1.0,
        rebalance_strategy="Never",
        annual_base_expenses=0.0,
        monthly_ahv_pension=0.0,
        health_insurance_monthly=0.0,
        annual_fee_rate=0.01,
    )
    hat = run_simulation(cfg_at, np.zeros((1, 12, 5)), np.zeros((1, 1)))
    assert hat["liquid_assets_by_class"][0, 0, 0] == pytest.approx(990_000.0)
    assert hat["cost_basis_by_class"][0, 0, 0] == pytest.approx(1_000_000.0)
    assert hat["fees_paid"][0, 0] == pytest.approx(10_000.0)

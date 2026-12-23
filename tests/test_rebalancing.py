"""Unit tests for rebalancing strategies, Smart Cash Buffer, negative-return floor, and bankruptcy."""

import numpy as np
import pytest

from src.simulation_engine import run_simulation
from tests.helpers import make_config


def test_bankruptcy_outflow_and_5pct_debt_penalty():
    cfg = make_config(
        duration_years=2,
        initial_liquid_wealth=0.0,
        rebalance_strategy="Never",
        annual_base_expenses=100_000.0,
        cantonal_multiplier=1.0,
        municipal_multiplier=1.19,
    )
    history = run_simulation(cfg, np.zeros((1, 24, 5)))

    # Year 0: 100k expenses + 568.05 CHF min AHV contribution.
    assert history["liquid_assets"][0, 0] == pytest.approx(-100_568.05)
    # Year 1: prior debt compounds at 5% APY for 12 months, plus another 100,568.05.
    assert history["liquid_assets"][1, 0] == pytest.approx(-100_568.05 * 1.05 - 100_568.05, rel=1e-9)


def test_negative_market_returns_floor_asset_balance_at_zero():
    cfg = make_config(initial_liquid_wealth=100_000.0, rebalance_strategy="Never", annual_base_expenses=0.0)
    ret = np.zeros((1, 12, 5))
    ret[:, 0, 0] = -1.5
    history = run_simulation(cfg, ret)
    # Stocks floor at 0 (never -50k); only minimum AHV contribution (568.05 CHF) goes to negative cash.
    assert history["net_worth"][0, 0] == pytest.approx(-568.05)


@pytest.mark.parametrize("strategy", ["Monthly", "Quarterly", "Yearly", "Cash Tent", "Threshold"])
def test_no_rebalance_when_bankrupt(strategy):
    """Run 2 years from zero wealth so Year 1 starts bankrupt, exercising both intra-year and EOY guards."""
    cfg = make_config(
        duration_years=2,
        initial_liquid_wealth=0.0,
        alloc_us_stocks=0.5,
        alloc_non_us_stocks=0.3,
        alloc_chf_cash=0.2,
        rebalance_strategy=strategy,
        rebalance_threshold=0.01,
        enable_smart_selling=False,
        annual_base_expenses=50_000.0,
    )
    history = run_simulation(cfg, np.zeros((1, 24, 5)))
    for yr in (0, 1):
        assets = history["liquid_assets_by_class"][yr, 0]
        np.testing.assert_allclose(assets[[0, 1, 3, 4]], 0.0)
        assert assets[2] < 0.0


def test_smart_cash_buffer_preserves_wealth_in_downturn():
    def run(enabled: bool):
        cfg = make_config(
            duration_years=2,
            enable_smart_selling=enabled,
            initial_liquid_wealth=100_000.0,
            alloc_us_stocks=0.5,
            alloc_chf_cash=0.5,
            rebalance_strategy="Monthly",
            annual_base_expenses=10_000.0,
        )
        ret = np.full((1, 24, 5), -0.05)
        ret[:, :, 2] = 0.0
        return run_simulation(cfg, ret)

    assert run(True)["net_worth"][-1, 0] > run(False)["net_worth"][-1, 0]


def test_smart_cash_buffer_stasis_sufficient_and_insufficient_cash():
    ret = np.zeros((1, 12, 5))
    ret[0, 0, 0] = -0.10  # US drops 50k -> 45k; cash stays 50k

    # Case A: cash covers full deficit (10k + 568.05 AHV + 4.38 wealth tax = 10,572.43); stocks untouched at 45k.
    cfg_a = make_config(
        enable_smart_selling=True,
        initial_liquid_wealth=100_000.0,
        alloc_us_stocks=0.5,
        alloc_chf_cash=0.5,
        rebalance_strategy="Monthly",
        annual_base_expenses=10_000.0,
        cantonal_multiplier=1.0,
        municipal_multiplier=1.19,
    )
    assets_a = run_simulation(cfg_a, ret)["liquid_assets_by_class"][0, 0]
    assert assets_a[0] == pytest.approx(45_000.0)
    assert assets_a[2] == pytest.approx(39_427.57)

    # Case B: cash (50k) < deficit (60,568.05); cash empties to 0 and remainder comes from stocks.
    cfg_b = make_config(
        enable_smart_selling=True,
        initial_liquid_wealth=100_000.0,
        alloc_us_stocks=0.5,
        alloc_chf_cash=0.5,
        rebalance_strategy="Monthly",
        annual_base_expenses=60_000.0,
        cantonal_multiplier=1.0,
        municipal_multiplier=1.19,
    )
    assets_b = run_simulation(cfg_b, ret)["liquid_assets_by_class"][0, 0]
    assert assets_b[2] == pytest.approx(0.0)
    assert assets_b[0] == pytest.approx(34_431.95)


def test_quarterly_rebalancing():
    ret = np.zeros((1, 12, 5))
    ret[0, 0, 0] = 0.5  # Month 0: US 75k, Non-US 50k -> Month 2 rebalance to 62.5k / 62.5k
    ret[0, 3, 1] = 0.5  # Month 3: Non-US 93.75k -> Month 11 rebalance: 78.125k each minus half of (568.05 + 82.39875)

    cfg = make_config(
        initial_liquid_wealth=100_000.0,
        alloc_us_stocks=0.5,
        alloc_non_us_stocks=0.5,
        rebalance_strategy="Quarterly",
        annual_base_expenses=0.0,
        cantonal_multiplier=1.0,
        municipal_multiplier=1.19,
    )
    assets = run_simulation(cfg, ret)["liquid_assets_by_class"][0, 0]
    assert assets[0] == pytest.approx(77_799.775625)
    assert assets[1] == pytest.approx(77_799.775625)


def test_threshold_rebalancing_intra_year_trigger_and_no_trigger():
    cfg = make_config(
        initial_liquid_wealth=100_000.0,
        alloc_us_stocks=0.5,
        alloc_chf_cash=0.5,
        rebalance_strategy="Threshold",
        rebalance_threshold=0.10,
        annual_base_expenses=0.0,
    )

    # Triggered in month 2: stocks drift to 62.18% (> 60%) -> rebalanced to 50/50.
    ret_trig = np.zeros((1, 12, 5))
    ret_trig[0, 0, 0], ret_trig[0, 1, 0], ret_trig[0, 2, 0] = 0.15, 0.30, 0.10
    h_trig = run_simulation(cfg, ret_trig)
    assets_trig = h_trig["liquid_assets_by_class"][0, 0]
    expected_total = 132_225.0 - float(h_trig["taxes_paid"][0, 0])
    assert assets_trig[0] == pytest.approx(expected_total / 2.0)
    assert assets_trig[2] == pytest.approx(expected_total / 2.0)

    # Not triggered: drift is only 3.49% (< 10%), so 57.5/107.5 ratio persists after proportional tax sale.
    ret_no = np.zeros((1, 12, 5))
    ret_no[0, 0, 0] = 0.15
    h_no = run_simulation(cfg, ret_no)
    assets_no = h_no["liquid_assets_by_class"][0, 0]
    total_no = 107_500.0 - float(h_no["taxes_paid"][0, 0])
    assert assets_no[0] == pytest.approx(total_no * (57.5 / 107.5))
    assert assets_no[2] == pytest.approx(total_no * (50.0 / 107.5))


def test_threshold_rebalancing_triggers_at_year_end_month_11():
    """Drift occurring strictly in December (month 11) must still trigger the EOY Threshold rebalance."""
    cfg = make_config(
        start_age=65,
        initial_liquid_wealth=100_000.0,
        alloc_us_stocks=0.5,
        alloc_chf_cash=0.5,
        rebalance_strategy="Threshold",
        rebalance_threshold=0.05,
        annual_base_expenses=0.0,
        cantonal_multiplier=0.0,
        municipal_multiplier=0.0,
    )
    ret = np.zeros((1, 12, 5))
    ret[0, 11, 0] = 0.50  # Month 11: US 75k vs Cash 50k -> weight 60% (drift 10% > 5%)
    assets = run_simulation(cfg, ret)["liquid_assets_by_class"][0, 0]
    assert assets[0] == pytest.approx(62_500.0)
    assert assets[2] == pytest.approx(62_500.0)

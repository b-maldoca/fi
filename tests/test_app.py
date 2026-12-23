"""End-to-end smoke tests for the Streamlit UI (`app.py`) via Streamlit's AppTest.

These catch wiring errors (bad imports, invalid SimConfig construction, widget
key collisions) that the engine unit tests cannot see.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np
import pytest

import src.safe_spending as safe_spending_mod
from src.historic_returns import (
    HISTORIC_REAL_CHF_APPRECIATION,
    HISTORIC_RETURNS_GOLD_CHF,
    HISTORIC_RETURNS_NON_US_CHF,
    HISTORIC_RETURNS_US_CHF,
    HISTORIC_SWISS_INFLATION,
    ppp_adjusted_annual_returns,
)
from src.historic_returns_eur import HISTORIC_AUSTRIAN_INFLATION, HISTORIC_REAL_EUR_APPRECIATION
from src.simulation_engine import historic_lognormal_params
from src.tax_engine import calculate_capital_withdrawal_tax
from src.tax_engine_at import HEALTH_SELF_INSURANCE_MONTHLY

pytestmark = pytest.mark.slow

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
APP_TIMEOUT_S = 120


def _num(at, label: str, *, prefix: bool = False):
    return next(n for n in at.number_input if (n.label.startswith(label) if prefix else n.label == label))


def _select(at, label: str):
    return next(s for s in at.selectbox if s.label == label)


def _slider(at, prefix: str):
    return next(s for s in at.slider if s.label.startswith(prefix))


def _select_austria(at) -> None:
    _select(at, "Country").set_value("Austria")


def _configure_fast(at, *, safe_spending: bool, fast_runs: bool) -> None:
    if not safe_spending:
        at.sidebar.checkbox(key="safe_spending_enabled").set_value(False)
    if fast_runs:
        _num(at.sidebar, "Number of Monte Carlo Runs").set_value(100)
        _num(at.sidebar, "Number of Bootstrapping Runs").set_value(100)


def _start_fast():
    at = AppTest.from_file(APP_FILE, default_timeout=APP_TIMEOUT_S)
    at.run()
    _configure_fast(at, safe_spending=False, fast_runs=True)
    return at


def _run(setup=None, *, safe_spending: bool = False, fast_runs: bool = True):
    at = AppTest.from_file(APP_FILE, default_timeout=APP_TIMEOUT_S)
    at.run()
    if setup is not None:
        _configure_fast(at, safe_spending=safe_spending, fast_runs=fast_runs)
        setup(at)
        at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _decode_plotly_array(vals):
    if isinstance(vals, dict):
        return np.frombuffer(base64.b64decode(vals["bdata"]), dtype=vals["dtype"])
    return vals


@pytest.fixture(scope="module")
def ch_default_app():
    return _run()


@pytest.fixture(scope="module")
def at_default_app():
    return _run(_select_austria, safe_spending=True, fast_runs=False)


def test_app_runs_with_defaults(ch_default_app):
    at = ch_default_app
    assert not at.error, [e.value for e in at.error]
    assert _num(at, "Gold").value == pytest.approx(5.0)
    assert _num(at, "Bitcoin").value == pytest.approx(5.0)
    assert [h.value for h in at.main.header] == ["Historic Backtesting", "Historic Bootstrapping", "Monte Carlo"]
    tldr_els = [m for m in at.markdown if m.value.startswith("### ")]
    tldr = [m.value for m in tldr_els]
    assert len(tldr) == 3 and all(any(k in t for k in ("BROKE", "SHORTFALL", "RICH", "DEAD")) for t in tldr)
    assert all(all(k in m.proto.help for k in ("RICH", "DEAD", "SHORTFALL", "BROKE")) for m in tldr_els)
    assert sum(1 for m in at.metric if m.label == "Probability of Success") == 3
    assert sum(1 for m in at.metric if m.label == "Depletion Rate (NW ≤ 0)") == 3
    assert sum(1 for m in at.metric if m.label == "Depletion Age (Min / Med)") == 3
    assert sum(1 for m in at.metric if m.label == "Shortfall Rate (Real NW ≤ Target)") == 3
    assert sum(1 for m in at.metric if m.label == "Shortfall Age (Min / Med)") == 3

    hist_column = next(col for col in at.columns if col.get("plotly_chart"))
    hist_charts = [json.loads(c.proto.spec) for c in hist_column.get("plotly_chart")]
    assert len(hist_charts) == 7
    all_charts = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    assert len(all_charts) == 21

    nw_names = [t["name"] for t in hist_charts[0]["data"] if t.get("showlegend") is not False]
    assert nw_names[:5] == ["Min Across Cohorts", "25th Pct", "50th Pct", "75th Pct", "Max Across Cohorts"]
    assert [t["name"] for t in hist_charts[1]["data"]] == [
        "Solvent (NW > 0)",
        "Liquid Solvent (Liquid > 0)",
        "Above Target (50% Start NW)",
    ]
    assert [t["name"] for t in hist_charts[2]["data"]] == [
        "Dividends",
        "Cash Interest",
        "AHV Pension",
        "Capital Sold",
        "Start Withdrawal (Real)",
    ]
    assert [t["name"] for t in hist_charts[3]["data"]] == [
        "Living Expenses (50th Pct)",
        "Taxes Paid (50th Pct)",
        "Living Expenses (Worst Cohort)",
        "Taxes Paid (Worst Cohort)",
        "Start Withdrawal (Real)",
    ]
    assert [t["name"] for t in all_charts[10]["data"]] == [t["name"] for t in all_charts[17]["data"]] == [
        "Living Expenses (50th Pct)",
        "Taxes Paid (50th Pct)",
        "Living Expenses (5th Pct)",
        "Taxes Paid (5th Pct)",
        "Start Withdrawal (Real)",
    ]
    x_vals = _decode_plotly_array(hist_charts[0]["data"][0]["x"])
    assert (int(x_vals[0]), int(x_vals[-1])) == (40, 89)
    wr_traces = hist_charts[4]["data"]
    assert [t["name"] for t in wr_traces] == ["Min Across Cohorts", "25th Pct", "50th Pct", "75th Pct", "Max Across Cohorts"]
    assert wr_traces[0]["line"]["color"] == "purple"
    assert wr_traces[-1]["line"]["color"] == "crimson"
    assert [t["name"] for t in hist_charts[5]["data"]] == [
        "Effective Tax Rate (50th Pct)",
        "Average Income Tax Rate (50th Pct)",
    ]
    assert [t["name"] for t in hist_charts[6]["data"]] == [
        "CHF Cash",
        "US Stocks",
        "Non-US Stocks",
        "Gold",
        "Bitcoin",
        "Pillar 2 & 3a",
    ]

    severity = ["Depleted", "Failed", "Recovered", "Never breached"]
    assert len(at.dataframe) == 7
    for i, df in enumerate(at.dataframe[:6]):
        v = df.value
        assert {"Depletion Age", "Shortfall Age", "Outcome", "Yrs in Shortfall", "Min NW (Real)"} <= set(v.columns)
        assert "Min Real Exp" not in v.columns and "Min NW (Nom)" not in v.columns
        assert bool(df.proto.columns)
        if i % 2 == 0:
            assert v["Final NW (Real)"].is_monotonic_decreasing
            continue
        groups = [severity.index(o) for o in v["Outcome"]]
        assert groups == sorted(groups)
        assert v[v["Outcome"] == "Recovered"]["Yrs in Shortfall"].is_monotonic_decreasing

    inspector_df = at.dataframe[6].value
    assert len(inspector_df) == 50
    assert {"Age", "Calendar Yr", "Start NW", "End NW", "Total Taxes", "Fees (TER)", "Status"} <= set(inspector_df.columns)
    # Regression: Real-mode tax breakdown hover must never display negative-zero "-0 CHF".
    for idx in (3, 10, 17):
        taxes_bar = all_charts[idx]["data"][1]
        assert all("-0 CHF" not in text for text in taxes_bar["customdata"])


@pytest.mark.parametrize("spending", ["Static", "Dynamic (Floor & Ceiling)"])
def test_app_runs_with_other_spending_strategies(spending):
    at = _run(lambda a: _select(a, "Spending Model").set_value(spending))
    assert not at.error, [e.value for e in at.error]


def test_app_rejects_allocation_not_summing_to_100():
    at = _run(lambda a: _num(a, "US Stocks").set_value(10.0))
    assert any("must sum to exactly 100%" in e.value for e in at.error)
    assert not at.main.header


def test_two_step_allocation_edit_preserves_inputs_below_allocation():
    """Editing an allocation across two reruns (intermediate sum != 100%) must not drop or reset
    widgets below the allocation section (cash return, bracket indexation, expenses, MC runs)."""
    at = _start_fast()
    at.sidebar.number_input(key="annual_expenses").set_value(100_000)
    at.run()

    twr_before = at.sidebar.number_input(key="vanguard_target_rate_pct").value
    at.sidebar.number_input(key="alloc_us_pct").set_value(45.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("must sum to exactly 100%" in e.value for e in at.error)
    assert not at.main.header
    assert at.sidebar.number_input(key="vanguard_target_rate_pct").disabled
    assert at.sidebar.number_input(key="vanguard_target_rate_pct").value == pytest.approx(twr_before)

    at.sidebar.number_input(key="annual_expenses").set_value(105_000)
    at.run()
    assert at.sidebar.number_input(key="vanguard_target_rate_pct").value == pytest.approx(twr_before)

    at.sidebar.number_input(key="alloc_non_us_pct").set_value(35.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.sidebar.number_input(key="ret_cash_pct").value == pytest.approx(1.0)
    assert at.sidebar.number_input(key="bracket_indexation_pct").value == pytest.approx(100.0)
    assert at.sidebar.number_input(key="annual_expenses").value == 105_000
    assert not at.sidebar.number_input(key="vanguard_target_rate_pct").disabled
    assert at.sidebar.number_input(key="vanguard_target_rate_pct").value > 105_000 / 3_000_000 * 100.0
    assert _num(at.sidebar, "Number of Monte Carlo Runs").value == 100


def test_dynamic_expense_ceiling_survives_floor_edit():
    """Editing Reduced Expense Floor must keep a custom Expanded Expense Ceiling unless floor exceeds it."""
    at = _start_fast()
    _select(at, "Spending Model").set_value("Dynamic (Floor & Ceiling)")
    at.run()

    at.sidebar.number_input(key="dynamic_expense_ceiling_pct").set_value(130.0)
    at.run()
    at.sidebar.number_input(key="dynamic_expense_floor_pct").set_value(80.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.number_input(key="dynamic_expense_ceiling_pct").value == pytest.approx(130.0)

    at.sidebar.number_input(key="dynamic_expense_floor_pct").set_value(140.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.number_input(key="dynamic_expense_ceiling_pct").value == pytest.approx(140.0)


def test_ppp_slider_help_matches_data_constant(ch_default_app):
    slider = _slider(ch_default_app, "Real CHF Appreciation")
    assert f"+{HISTORIC_REAL_CHF_APPRECIATION * 100:.2f}%" in slider.help
    steps = (HISTORIC_REAL_CHF_APPRECIATION * 100 - slider.min) / slider.step
    assert abs(steps - round(steps)) < 1e-9


def test_monte_carlo_defaults_are_calibrated_to_history(ch_default_app):
    at = ch_default_app
    mc_sub = next(s for s in at.sidebar.subheader if s.value == "Monte Carlo Parameters")
    assert "(+0.08)" in mc_sub.help
    assert "Note: Returns and inflation must be Nominal" in mc_sub.proto.help
    assert not at.sidebar.caption

    inputs = {n.label: n for n in at.number_input}
    assert _slider(at, "Real CHF Appreciation").value == 0.0
    us_mean, us_vol = historic_lognormal_params(ppp_adjusted_annual_returns(HISTORIC_RETURNS_US_CHF, 0.0))
    exus_mean, exus_vol = historic_lognormal_params(ppp_adjusted_annual_returns(HISTORIC_RETURNS_NON_US_CHF, 0.0))
    gold_mean, gold_vol = historic_lognormal_params(ppp_adjusted_annual_returns(HISTORIC_RETURNS_GOLD_CHF, 0.0))
    infl_mean = float(np.mean(HISTORIC_SWISS_INFLATION))
    infl_std = float(np.std(HISTORIC_SWISS_INFLATION, ddof=1))

    assert inputs["Inflation Mean (%)"].value == pytest.approx(round(infl_mean * 100, 1))
    assert inputs["Inflation Volatility (%)"].value == pytest.approx(round(infl_std * 100, 1))
    assert inputs["US Stocks Nominal Mean (%)"].value == pytest.approx(round(us_mean * 100, 1))
    assert inputs["Non-US Stocks Nominal Mean (%)"].value == pytest.approx(round(exus_mean * 100, 1))
    assert inputs["Equities Volatility (%)"].value == pytest.approx(round((us_vol + exus_vol) / 2 * 100, 1))
    assert inputs["Gold Volatility (%)"].value == pytest.approx(round(gold_vol * 100, 1))
    assert inputs["Gold Nominal Mean (%)"].value == pytest.approx(round(gold_mean * 100, 1))
    assert us_mean > historic_lognormal_params(HISTORIC_RETURNS_US_CHF)[0]
    assert inputs["Equities Volatility (%)"].value > 18.0
    for label in (
        "Inflation Mean (%)",
        "Inflation Volatility (%)",
        "US Stocks Nominal Mean (%)",
        "Non-US Stocks Nominal Mean (%)",
        "CHF Cash Nominal Mean (%)",
        "Gold Nominal Mean (%)",
        "Equities Volatility (%)",
        "Gold Volatility (%)",
    ):
        assert "Historic" in inputs[label].help, label
    for label in ("US Stocks Nominal Mean (%)", "Non-US Stocks Nominal Mean (%)", "Gold Nominal Mean (%)"):
        assert "beyond PPP" in inputs[label].help, label


def test_monte_carlo_default_means_follow_ppp_slider():
    at = _run(lambda a: _slider(a, "Real CHF Appreciation").set_value(round(HISTORIC_REAL_CHF_APPRECIATION * 100, 2)))
    inputs = {n.label: n for n in at.number_input}
    us_mean, us_vol = historic_lognormal_params(HISTORIC_RETURNS_US_CHF)
    exus_mean, exus_vol = historic_lognormal_params(HISTORIC_RETURNS_NON_US_CHF)
    gold_mean, gold_vol = historic_lognormal_params(HISTORIC_RETURNS_GOLD_CHF)
    assert inputs["US Stocks Nominal Mean (%)"].value == pytest.approx(round(us_mean * 100, 1))
    assert inputs["Non-US Stocks Nominal Mean (%)"].value == pytest.approx(round(exus_mean * 100, 1))
    assert inputs["Gold Nominal Mean (%)"].value == pytest.approx(round(gold_mean * 100, 1))
    assert inputs["Equities Volatility (%)"].value == pytest.approx(round((us_vol + exus_vol) / 2 * 100, 1))
    assert inputs["Gold Volatility (%)"].value == pytest.approx(round(gold_vol * 100, 1))
    labels = [s.value for s in at.sidebar.subheader]
    assert labels.index("Currency / PPP Assumption") < labels.index("Monte Carlo Parameters")


def test_user_edited_mc_return_preserved_when_ppp_slider_moves():
    at = _start_fast()
    _num(at, "US Stocks Nominal Mean (%)").set_value(7.0)
    at.run()
    _slider(at, "Real CHF Appreciation").set_value(round(HISTORIC_REAL_CHF_APPRECIATION * 100, 2))
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    inputs = {n.label: n for n in at.number_input}
    assert inputs["US Stocks Nominal Mean (%)"].value == pytest.approx(7.0)
    assert inputs["Non-US Stocks Nominal Mean (%)"].value == pytest.approx(
        round(historic_lognormal_params(HISTORIC_RETURNS_NON_US_CHF)[0] * 100, 1)
    )
    assert inputs["Gold Nominal Mean (%)"].value == pytest.approx(
        round(historic_lognormal_params(HISTORIC_RETURNS_GOLD_CHF)[0] * 100, 1)
    )

    # Returning the overridden input to the current PPP-calibrated default re-attaches it to the slider.
    raw_us_mean = historic_lognormal_params(HISTORIC_RETURNS_US_CHF)[0]
    ppp0_us_mean = historic_lognormal_params(ppp_adjusted_annual_returns(HISTORIC_RETURNS_US_CHF, 0.0))[0]
    at.sidebar.number_input(key="mc_ret_us_pct").set_value(round(raw_us_mean * 100, 1))
    at.run()
    _slider(at, "Real CHF Appreciation").set_value(0.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.number_input(key="mc_ret_us_pct").value == pytest.approx(round(ppp0_us_mean * 100, 1))


def test_vanguard_bidirectional_sync_and_sidebar_modes():
    at = _start_fast()
    initial_twr = _num(at, "Target Withdrawal Rate (%)").value

    _num(at, "Annual Base Expenses (CHF)").set_value(120_000)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert _num(at, "Target Withdrawal Rate (%)").value > initial_twr

    _num(at, "Target Withdrawal Rate (%)").set_value(2.50)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert _num(at, "Annual Base Expenses (CHF)").value < 120_000

    _select(at, "Frequency").set_value("Threshold")
    _num(at, "Number of Pillar 3a Accounts").set_value(0)
    _num(at, "Retirement Age").set_value(65)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert _num(at, "Balance per Pillar 3a Account (CHF)").disabled


# --------------------------------------------------------------------------- Austria (country switch)


def test_app_runs_in_austria_mode(at_default_app):
    at = at_default_app
    assert not at.error, [e.value for e in at.error]
    assert at.title[0].value == "Austria Early Retirement Simulator"
    assert [h.value for h in at.main.header] == ["Historic Backtesting", "Historic Bootstrapping", "Monte Carlo"]
    assert any("1922–1957" in w.value and "Swiss" in w.value for w in at.warning)
    mc_help = next(s for s in at.sidebar.subheader if s.value == "Monte Carlo Parameters").help
    assert "(-0.03)" in mc_help

    inputs = {n.label: n for n in at.number_input}
    assert "Pillar 2 (Freizügigkeitskonto)" not in inputs
    assert "Number of Pillar 3a Accounts" not in inputs
    assert "Municipal Multiplier (Steuerfuss, %)" not in inputs
    assert "Taxable Liquid Wealth (EUR)" in inputs and "EUR Cash" in inputs
    assert inputs["Taxable Liquid Wealth (EUR)"].value == 3_000_000
    assert "Expected Monthly Gross State Pension from age 65 (EUR, paid 14×/yr)" in inputs
    assert inputs["EUR Cash Nominal Mean (%)"].value == pytest.approx(2.0)
    assert inputs["Tax Bracket Indexation (% of CPI)"].value == pytest.approx(66.7)
    health = inputs["Health Self-Insurance (EUR/month, § 16 ASVG)"]
    assert not health.disabled and health.value == pytest.approx(HEALTH_SELF_INSURANCE_MONTHLY)
    assert "§ 19a" in health.help
    assert inputs["Health Insurance Real Growth (%/yr above CPI)"].value == pytest.approx(0.7)
    assert inputs["Inflation Mean (%)"].value == pytest.approx(round(float(np.mean(HISTORIC_AUSTRIAN_INFLATION)) * 100, 1))
    sidebar_subheaders = [s.value for s in at.sidebar.subheader]
    assert "Austrian Tax Assumptions" in sidebar_subheaders and "Zurich Tax Location" not in sidebar_subheaders
    assert f"+{HISTORIC_REAL_EUR_APPRECIATION * 100:.2f}%" in _slider(at, "Real EUR Appreciation").help

    hist_column = next(col for col in at.columns if col.get("plotly_chart"))
    hist_charts = [json.loads(c.proto.spec) for c in hist_column.get("plotly_chart")]
    assert [t["name"] for t in hist_charts[1]["data"]] == ["Solvent (NW > 0)", "Above Target (50% Start NW)"]
    assert [t["name"] for t in hist_charts[2]["data"]] == [
        "Dividends",
        "Cash Interest",
        "State Pension",
        "Capital Sold",
        "Start Withdrawal (Real)",
    ]
    taxes_bar = hist_charts[3]["data"][1]
    assert taxes_bar["name"] == "Taxes Paid (50th Pct)"
    assert "KESt" in taxes_bar["customdata"][0] and "Health insurance" in taxes_bar["customdata"][0]
    assert [t["name"] for t in hist_charts[5]["data"]] == [
        "Effective Tax Rate (50th Pct)",
        "Average Income Tax Rate (50th Pct)",
    ]
    alloc_names = [t["name"] for t in hist_charts[6]["data"]]
    assert alloc_names[0] == "EUR Cash" and "Pillar 2 & 3a" not in alloc_names
    y0_help = next(m for m in at.metric if m.label == "Annual Taxes (Year 0)").proto.help
    assert "(income tax + KESt)" in y0_help and "DA-1" not in y0_help
    assert sum(1 for m in at.metric if m.label.startswith("Pre-Pension Outflow")) == 3
    assert all("EUR" in m.value for m in at.metric if m.label == "Median Ending NW (Real)")
    cohort_sub = next(s for s in at.subheader if s.value == "Cohort Analysis")
    assert "Liq Age" not in cohort_sub.proto.help and "Pillar" not in cohort_sub.proto.help


def test_austria_has_no_us_withholding_input(at_default_app):
    at = at_default_app
    assert not any(s.label == "US Dividend Withholding Tax" for s in at.selectbox)
    labels = [m.label for m in at.metric]
    assert "US Withholding (Year 0)" not in labels
    assert "Annual Taxes (Year 0)" in labels
    assert sum(1 for label in labels if label == "Highest Safe Spending (95%)") == 3


def test_switching_country_resets_country_defaults():
    at = _start_fast()
    _select_austria(at)
    at.run()
    assert _num(at, "Taxable Liquid Wealth (EUR)").value == 3_000_000
    assert _num(at, "EUR Cash Nominal Mean (%)").value == pytest.approx(2.0)
    _select(at, "Country").set_value("Switzerland (Zurich)")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    inputs = {n.label: n for n in at.number_input}
    assert inputs["Taxable Liquid Wealth (CHF)"].value == 2_450_000
    assert inputs["CHF Cash Nominal Mean (%)"].value == pytest.approx(1.0)
    assert inputs["Tax Bracket Indexation (% of CPI)"].value == pytest.approx(100.0)
    assert "Pillar 2 (Freizügigkeitskonto)" in inputs
    assert at.title[0].value == "Zurich Early Retirement Simulator"
    assert not at.warning


def test_switching_country_keeps_custom_allocations_and_btc_mean():
    """Custom Cash, Gold, US Stocks, and Bitcoin mean must survive country switches (stable keys)."""
    at = _start_fast()
    _num(at, "US Stocks").set_value(38.0)
    _num(at, "CHF Cash").set_value(15.0)
    _num(at, "Gold").set_value(10.0)
    _num(at, "Bitcoin").set_value(7.0)
    _num(at, "Bitcoin Nominal Mean (%)").set_value(10.0)
    at.run()
    assert not at.error, [e.value for e in at.error]
    _select_austria(at)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    inputs = {n.label: n for n in at.number_input}
    assert inputs["US Stocks"].value == pytest.approx(38.0)
    assert inputs["EUR Cash"].value == pytest.approx(15.0)
    assert inputs["Gold"].value == pytest.approx(10.0)
    assert inputs["Bitcoin Nominal Mean (%)"].value == pytest.approx(10.0)
    assert inputs["Taxable Liquid Wealth (EUR)"].value == 3_000_000


def test_austrian_health_insurance_input_reaches_the_simulation():
    def pre_pension_outflows(a):
        return [m.value for m in a.metric if m.label.startswith("Pre-Pension Outflow")]

    at = _start_fast()
    _select_austria(at)
    at.run()
    before = pre_pension_outflows(at)
    _num(at, "Health Self-Insurance", prefix=True).set_value(83.49)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert _num(at, "Health Self-Insurance", prefix=True).value == pytest.approx(83.49)
    after = pre_pension_outflows(at)
    assert len(before) == len(after) == 3 and all(b != a for b, a in zip(before, after))


def test_identical_charts_in_two_columns_do_not_crash():
    def setup(at):
        _num(at, "Target Ending NW", prefix=True).set_value(0.0)
        _num(at, "Annual Base Expenses", prefix=True).set_value(50_000)

    at = _run(setup)
    assert len(at.get("plotly_chart")) == 21


def test_tax_hover_breakdown_sums_to_the_median_total():
    def setup(at):
        _select_austria(at)
        _select(at, "Frequency").set_value("Yearly")
        _select(at, "Spending Model").set_value("Static")

    at = _run(setup)
    charts = at.get("plotly_chart")
    assert len(charts) == 21
    for idx in (3, 10, 17):
        taxes_bar = json.loads(charts[idx].proto.spec)["data"][1]
        assert taxes_bar["name"] == "Taxes Paid (50th Pct)"
        y = _decode_plotly_array(taxes_bar["y"])
        for total, text in zip(y, taxes_bar["customdata"]):
            parts = [float(v.replace(",", "")) for v in re.findall(r": ([\d,]+) EUR", text)]
            assert len(parts) == 3
            assert sum(parts) == pytest.approx(float(total), abs=2.0)


def test_year_0_taxes_safe_spending_and_effective_tax_rate_in_switzerland(ch_default_app):
    at = ch_default_app
    metrics = {}
    for m in at.metric:
        metrics.setdefault(m.label, []).append(m)
    assert len(metrics["Highest Safe Spending (95%)"]) == 3
    assert all(m.value.endswith("CHF") and "vs. current" in m.proto.delta for m in metrics["Highest Safe Spending (95%)"])
    assert len(metrics["Effective Tax Rate (Lifetime)"]) == 3
    assert all("DA-1" in m.proto.help for m in metrics["Effective Tax Rate (Lifetime)"])
    for label in ("Annual Taxes (Year 0)", "Effective Tax Rate (Year 0)", "Gross Withdrawal Rate (Year 0)"):
        assert len(metrics[label]) == 1
    assert "Capital Withdrawal Tax (Day 1)" not in metrics
    assert "US withholding tax" in metrics["Annual Taxes (Year 0)"][0].proto.help
    us = metrics["US Withholding (Year 0)"][0]
    assert us.value.endswith("CHF") and us.proto.delta.startswith("DA-1 credit")
    assert _select(at, "US Dividend Withholding Tax").value.startswith("US-domiciled")


def test_day_1_capital_withdrawal_tax_is_shown_when_retiring_at_65():
    at = _run(lambda a: _num(a, "Retirement Age").set_value(65))
    day_1 = next(m for m in at.metric if m.label == "Capital Withdrawal Tax (Day 1)")
    assert day_1.value == f"{calculate_capital_withdrawal_tax(550_000.0):,.0f} CHF"
    assert [h.value for h in at.main.header] == ["Historic Backtesting", "Historic Bootstrapping", "Monte Carlo"]


def test_us_withholding_options_change_year_0_taxes():
    def year_0_taxes(at):
        value = next(m.value for m in at.metric if m.label == "Annual Taxes (Year 0)")
        return float(value.replace(" CHF", "").replace(",", ""))

    ignore = _run(lambda a: _select(a, "US Dividend Withholding Tax").set_value("Ignore US withholding tax"))
    da1 = _run(lambda a: _select(a, "US Dividend Withholding Tax").set_value("US-domiciled (15% withheld, DA-1 credit)"))
    ireland = _run(lambda a: _select(a, "US Dividend Withholding Tax").set_value("Ireland-domiciled ETF (15% lost in the fund)"))
    assert next(m.value for m in ignore.metric if m.label == "US Withholding (Year 0)") == "Ignored"
    assert year_0_taxes(ignore) < year_0_taxes(da1) < year_0_taxes(ireland)
    assert "after the DA-1 credit" in next(m for m in da1.metric if m.label == "Annual Taxes (Year 0)").proto.help
    assert "after the DA-1 credit" not in next(m for m in ignore.metric if m.label == "Annual Taxes (Year 0)").proto.help
    assert "after the DA-1 credit" not in next(m for m in ireland.metric if m.label == "Annual Taxes (Year 0)").proto.help
    assert not any(m.label.startswith("Highest Safe Spending") for m in da1.metric)


def test_country_only_inputs_survive_a_round_trip():
    option = "Ireland-domiciled ETF (15% lost in the fund)"

    def select_country(at, label):
        _select(at, "Country").set_value(label)
        at.run()

    at = _start_fast()
    _select(at, "US Dividend Withholding Tax").set_value(option)
    _num(at, "Pillar 2", prefix=True).set_value(300_000)
    _num(at, "Number of Pillar 3a", prefix=True).set_value(3)
    _num(at, "AHV Claiming Age").set_value(68)
    _num(at, "Municipal Multiplier", prefix=True).set_value(100.0)
    at.run()
    select_country(at, "Austria")
    assert not any(n.label == "AHV Claiming Age" for n in at.number_input)
    _num(at, "Health Self-Insurance", prefix=True).set_value(400.0)
    at.run()
    select_country(at, "Switzerland (Zurich)")
    assert not at.exception, [e.value for e in at.exception]
    assert not at.warning, [w.value for w in at.warning]
    assert _select(at, "US Dividend Withholding Tax").value == option
    assert _num(at, "Pillar 2", prefix=True).value == 300_000
    assert _num(at, "Number of Pillar 3a", prefix=True).value == 3
    assert _num(at, "AHV Claiming Age").value == 68
    assert _num(at, "Municipal Multiplier", prefix=True).value == pytest.approx(100.0)
    assert next(m for m in at.metric if m.label == "US Withholding (Year 0)").proto.delta == ""
    select_country(at, "Austria")
    assert _num(at, "Health Self-Insurance", prefix=True).value == pytest.approx(400.0)


def test_safe_spending_cache_hits_when_expenses_change(monkeypatch):
    """Editing Annual Base Expenses must hit `_safe_spending_cached` and keep Highest Safe Spending unchanged."""
    orig = safe_spending_mod.find_highest_safe_spending
    calls = []

    def spy(*args, **kwargs):
        calls.append(args[0].annual_base_expenses)
        return orig(*args, **kwargs)

    monkeypatch.setattr(safe_spending_mod, "find_highest_safe_spending", spy)

    at = AppTest.from_file(APP_FILE, default_timeout=APP_TIMEOUT_S)
    at.run()
    calls.clear()
    _configure_fast(at, safe_spending=True, fast_runs=True)
    _num(at.sidebar, "Random Seed").set_value(777)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    before_vals = [m.value for m in at.metric if m.label == "Highest Safe Spending (95%)"]
    assert len(before_vals) == 3
    calls_after_first = len(calls)
    assert calls_after_first == 3

    at.sidebar.number_input(key="annual_expenses").set_value(115_000)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [m.value for m in at.metric if m.label == "Highest Safe Spending (95%)"] == before_vals
    assert len(calls) == calls_after_first


def test_real_vs_nominal_display_toggle_scales_charts_and_inspector():
    at = _start_fast()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.radio(key="display_currency_mode").value == "Real (Today's money)"

    def _median_nw_end(a):
        col = next(c for c in a.columns if c.get("plotly_chart"))
        spec = json.loads(col.get("plotly_chart")[0].proto.spec)
        med = next(t for t in spec["data"] if t.get("name") == "50th Pct")
        return float(_decode_plotly_array(med["y"])[-1]), spec

    real_end, real_spec = _median_nw_end(at)
    real_insp_end = float(at.dataframe[6].value["End NW"].iloc[-1])
    assert "Today's CHF" in real_spec["layout"]["yaxis"]["title"]["text"]

    at.radio(key="display_currency_mode").set_value("Nominal (Future money)")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    nom_end, nom_spec = _median_nw_end(at)
    nom_insp_end = float(at.dataframe[6].value["End NW"].iloc[-1])
    assert "Nominal CHF" in nom_spec["layout"]["yaxis"]["title"]["text"]
    assert nom_end > real_end * 1.5
    assert nom_insp_end > real_insp_end * 1.5


def test_ahv_claiming_age_fee_drag_and_year_inspector_controls():
    at = _start_fast()
    _num(at, "Annual Portfolio Fee / TER (%)").set_value(0.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Fees (TER)" not in at.dataframe[6].value.columns
    nw_zero_fee = float(at.dataframe[6].value["End NW"].iloc[-1])

    _num(at, "Annual Portfolio Fee / TER (%)").set_value(1.0)
    _num(at, "AHV Claiming Age").set_value(70)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Effective AHV from age 70" in c.value and "+31.5%" in c.value for c in at.sidebar.caption)
    assert any(m.label.startswith("Pre-AHV Outflow (< Age 70") for m in at.metric)
    assert "Fees (TER)" in at.dataframe[6].value.columns
    assert float(at.dataframe[6].value["End NW"].iloc[-1]) < nw_zero_fee

    # Switch inspector to Monte Carlo + Custom Run and Historic Backtesting + Worst Path.
    at.selectbox(key="inspector_engine").set_value("Monte Carlo")
    at.selectbox(key="inspector_preset").set_value("Custom Cohort / Run")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Year" in at.dataframe[6].value.columns and len(at.dataframe[6].value) == 50

    at.selectbox(key="inspector_engine").set_value("Historic Backtesting")
    at.selectbox(key="inspector_preset").set_value("Worst Path")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Calendar Yr" in at.dataframe[6].value.columns and len(at.dataframe[6].value) == 50
    # Regression: changing duration updates Selected Path even if run_idx is unchanged.
    _num(at.sidebar, "Simulation Duration (Years)").set_value(49)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    path_metric = next(m for m in at.metric if m.label == "Path").value
    selected_box = next(t for t in at.text_input if t.label == "Selected Path").value
    assert selected_box == path_metric and len(at.dataframe[6].value) == 49

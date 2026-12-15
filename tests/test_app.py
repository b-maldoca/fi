"""End-to-end smoke tests for the Streamlit UI (`app.py`) via Streamlit's AppTest.

These catch wiring errors (bad imports, invalid SimConfig construction, widget
key collisions) that the engine unit tests cannot see.
"""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")
APP_TIMEOUT_S = 120


def _configure_fast(at, *, safe_spending: bool, fast_runs: bool) -> None:
    if not safe_spending:
        at.sidebar.checkbox(key="safe_spending_enabled").set_value(False)
    if fast_runs:
        next(n for n in at.sidebar.number_input if n.label == "Number of Monte Carlo Runs").set_value(100)
        next(n for n in at.sidebar.number_input if n.label == "Number of Bootstrapping Runs").set_value(100)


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
    return at


def test_app_runs_with_defaults():
    at = _run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    headers = [h.value for h in at.main.header]
    assert headers == ["Historic Backtesting", "Historic Bootstrapping", "Monte Carlo"]
    tldr_els = [m for m in at.markdown if m.value.startswith("### ")]
    tldr = [m.value for m in tldr_els]
    assert len(tldr) == 3 and all(any(k in t for k in ("BROKE", "SHORTFALL", "RICH", "DEAD")) for t in tldr)
    assert all(all(k in m.proto.help for k in ("RICH", "DEAD", "SHORTFALL", "BROKE")) for m in tldr_els)
    assert sum(1 for m in at.metric if m.label == "Probability of Success") == 3
    assert sum(1 for m in at.metric if m.label == "Depletion Rate (NW ≤ 0)") == 3
    assert sum(1 for m in at.metric if m.label == "Depletion Age (Min / Med)") == 3
    assert sum(1 for m in at.metric if m.label == "Shortfall Rate (Real NW ≤ Target)") == 3
    assert sum(1 for m in at.metric if m.label == "Shortfall Age (Min / Med)") == 3
    # Historic Backtesting column (column 0):
    # chart 0 = Net Worth Trajectory, chart 1 = Portfolio Survival by Age,
    # chart 2 = Income vs Required Cash, chart 3 = Annual Withdrawal Breakdown,
    # chart 4 = Withdrawal Rate, chart 5 = Tax Rates, chart 6 = Asset Allocation Development.
    import json
    # The first column holding charts is Historic Backtesting (the Year-0 Taxes row above has none).
    hist_column = next(col for col in at.columns if col.get("plotly_chart"))
    hist_charts = [json.loads(c.proto.spec) for c in hist_column.get("plotly_chart")]
    assert len(hist_charts) == 7
    nw_names = [t["name"] for t in hist_charts[0]["data"] if t.get("showlegend") is not False]
    surv_names = [t["name"] for t in hist_charts[1]["data"]]
    inc_hist_names = [t["name"] for t in hist_charts[2]["data"]]
    wb_hist_names = [t["name"] for t in hist_charts[3]["data"]]
    all_charts = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    assert len(all_charts) == 21
    wb_boot_names = [t["name"] for t in all_charts[10]["data"]]
    wb_mc_names = [t["name"] for t in all_charts[17]["data"]]
    wr_traces = [t for t in hist_charts[4]["data"]]
    tr_names = [t["name"] for t in hist_charts[5]["data"]]
    assert nw_names[:5] == ["Min Across Cohorts", "25th Pct", "50th Pct", "75th Pct", "Max Across Cohorts"]
    assert surv_names == ["Solvent (NW > 0)", "Liquid Solvent (Liquid > 0)", "Above Target (50% Start NW)"]
    assert inc_hist_names == ["Dividends", "Cash Interest", "AHV Pension", "Capital Sold", "Inflation-Adj Start"]
    assert wb_hist_names == [
        "Living Expenses (50th Pct)",
        "Taxes Paid (50th Pct)",
        "Living Expenses (Worst Cohort)",
        "Taxes Paid (Worst Cohort)",
        "Inflation-Adj Start",
    ]
    assert wb_boot_names == wb_mc_names == [
        "Living Expenses (50th Pct)",
        "Taxes Paid (50th Pct)",
        "Living Expenses (5th Pct)",
        "Taxes Paid (5th Pct)",
        "Inflation-Adj Start",
    ]
    # Chart age axis uses the retirement age lived during each simulation year (40 .. 89).
    x_vals = hist_charts[0]["data"][0]["x"]
    if isinstance(x_vals, dict):
        # Plotly binary array or list depending on version
        import base64
        import numpy as np
        arr = np.frombuffer(base64.b64decode(x_vals["bdata"]), dtype=x_vals["dtype"])
        assert (int(arr[0]), int(arr[-1])) == (40, 89)
    else:
        assert (x_vals[0], x_vals[-1]) == (40, 89)
    assert [t["name"] for t in wr_traces] == ["Min Across Cohorts", "25th Pct", "50th Pct", "75th Pct", "Max Across Cohorts"]
    assert wr_traces[0]["line"]["color"] == "purple"
    assert wr_traces[-1]["line"]["color"] == "crimson"
    assert tr_names == ["Effective Tax Rate (50th Pct)", "Average Income Tax Rate (50th Pct)"]
    alloc_names = [t["name"] for t in hist_charts[6]["data"]]
    assert alloc_names == ["CHF Cash", "US Stocks", "Non-US Stocks", "Gold", "Bitcoin", "Pillar 2 & 3a"]
    for df in at.dataframe:
        assert "Depletion Age" in df.value.columns
        assert "Shortfall Age" in df.value.columns
        assert "Min Real Exp" not in df.value.columns
        assert bool(df.proto.columns)
    # Tables alternate Best / Worst per column. Best: Final NW (Real) descending.
    # Worst: Outcome severity groups in order, each group sorted by its own key.
    severity = ["Depleted", "Failed", "Recovered", "Never breached"]
    for i, df in enumerate(at.dataframe):
        v = df.value
        assert {"Outcome", "Yrs in Shortfall", "Min NW (Real)"} <= set(v.columns)
        assert "Min NW (Nom)" not in v.columns
        if i % 2 == 0:
            assert v["Final NW (Real)"].is_monotonic_decreasing
            continue
        groups = [severity.index(o) for o in v["Outcome"]]
        assert groups == sorted(groups)
        recovered = v[v["Outcome"] == "Recovered"]
        assert recovered["Yrs in Shortfall"].is_monotonic_decreasing



@pytest.mark.parametrize("spending", ["Static", "Dynamic (Floor & Ceiling)"])
def test_app_runs_with_other_spending_strategies(spending):
    def setup(at):
        next(s for s in at.selectbox if s.label == "Spending Model").set_value(spending)
    at = _run(setup)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_app_rejects_allocation_not_summing_to_100():
    def setup(at):
        next(n for n in at.number_input if n.label == "US Stocks").set_value(10.0)
    at = _run(setup)
    assert not at.exception
    assert any("must sum to exactly 100%" in e.value for e in at.error)
    assert not at.main.header  # st.stop() before any results are rendered


def test_two_step_allocation_edit_preserves_inputs_below_allocation():
    """Editing an allocation across two reruns (intermediate sum != 100%) must not drop or reset
    widgets below the allocation section (cash return, bracket indexation, expenses, MC runs)."""
    at = _start_fast()
    at.sidebar.number_input(key="annual_expenses").set_value(100_000)
    at.run()

    # Step 1: invalid sum (95%) stops before main results, renders the full sidebar, and disables TWR sync.
    twr_before = at.sidebar.number_input(key="vanguard_target_rate_pct").value
    at.sidebar.number_input(key="alloc_us_pct").set_value(45.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("must sum to exactly 100%" in e.value for e in at.error)
    assert not at.main.header
    assert at.sidebar.number_input(key="vanguard_target_rate_pct").disabled
    assert at.sidebar.number_input(key="vanguard_target_rate_pct").value == pytest.approx(twr_before)

    # Editing Annual Base Expenses while allocation is invalid must not write a bogus 0-tax TWR.
    at.sidebar.number_input(key="annual_expenses").set_value(105_000)
    at.run()
    assert at.sidebar.number_input(key="vanguard_target_rate_pct").value == pytest.approx(twr_before)

    # Step 2: restore sum to 100% — every input below the allocation section must keep its value,
    # and TWR resyncs with taxes included.
    at.sidebar.number_input(key="alloc_non_us_pct").set_value(35.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.sidebar.number_input(key="ret_cash_pct").value == pytest.approx(1.0)
    assert at.sidebar.number_input(key="bracket_indexation_pct").value == pytest.approx(100.0)
    assert at.sidebar.number_input(key="annual_expenses").value == 105_000
    assert not at.sidebar.number_input(key="vanguard_target_rate_pct").disabled
    assert at.sidebar.number_input(key="vanguard_target_rate_pct").value > 105_000 / 3_000_000 * 100.0
    assert next(n for n in at.sidebar.number_input if n.label == "Number of Monte Carlo Runs").value == 100


def test_dynamic_expense_ceiling_survives_floor_edit():
    """Editing Reduced Expense Floor must keep a custom Expanded Expense Ceiling unless floor exceeds it."""
    at = _start_fast()
    next(s for s in at.selectbox if s.label == "Spending Model").set_value("Dynamic (Floor & Ceiling)")
    at.run()

    at.sidebar.number_input(key="dynamic_expense_ceiling_pct").set_value(130.0)
    at.run()
    at.sidebar.number_input(key="dynamic_expense_floor_pct").set_value(80.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.number_input(key="dynamic_expense_ceiling_pct").value == pytest.approx(130.0)

    # Raising the floor above the ceiling clamps the ceiling up cleanly without an exception.
    at.sidebar.number_input(key="dynamic_expense_floor_pct").set_value(140.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.number_input(key="dynamic_expense_ceiling_pct").value == pytest.approx(140.0)


def test_ppp_slider_help_matches_data_constant():
    from src.historic_returns import HISTORIC_REAL_CHF_APPRECIATION
    at = _run()
    slider = next(s for s in at.slider if s.label.startswith("Real CHF Appreciation"))
    assert f"+{HISTORIC_REAL_CHF_APPRECIATION * 100:.2f}%" in slider.help
    # The advertised historic value must be selectable on the slider grid.
    steps = (HISTORIC_REAL_CHF_APPRECIATION * 100 - slider.min) / slider.step
    assert abs(steps - round(steps)) < 1e-9


def test_monte_carlo_defaults_are_calibrated_to_history():
    import numpy as np
    from src.historic_returns import (
        HISTORIC_RETURNS_GOLD_CHF,
        HISTORIC_RETURNS_NON_US_CHF,
        HISTORIC_RETURNS_US_CHF,
        HISTORIC_SWISS_INFLATION,
        ppp_adjusted_annual_returns,
    )
    from src.simulation_engine import historic_lognormal_params
    at = _run()
    mc_help = next(s for s in at.sidebar.subheader if s.value == "Monte Carlo Parameters").help
    assert "(+0.08)" in mc_help  # gold / US equity coupling = CHF history
    inputs = {n.label: n for n in at.number_input}
    # The PPP slider defaults to 0.00%, so the MC means are calibrated on the PPP-neutral history,
    # i.e. the same series the Historic and Bootstrapping engines run under by default.
    slider = next(s for s in at.slider if s.label.startswith("Real CHF Appreciation"))
    assert slider.value == 0.0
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
    # PPP-neutral means sit above the raw history, which still embeds the historic FX drag.
    raw_us_mean, _ = historic_lognormal_params(HISTORIC_RETURNS_US_CHF)
    assert us_mean > raw_us_mean
    # Sanity: the 1922-2025 CHF history is far more volatile than the old 15% placeholder.
    assert inputs["Equities Volatility (%)"].value > 18.0
    # Every MC return/vol input advertises its historic counterpart.
    for label in ("Inflation Mean (%)", "Inflation Volatility (%)", "US Stocks Nominal Mean (%)",
                  "Non-US Stocks Nominal Mean (%)", "CHF Cash Nominal Mean (%)", "Gold Nominal Mean (%)",
                  "Equities Volatility (%)", "Gold Volatility (%)"):
        assert "Historic" in inputs[label].help, label
    for label in ("US Stocks Nominal Mean (%)", "Non-US Stocks Nominal Mean (%)", "Gold Nominal Mean (%)"):
        assert "beyond PPP" in inputs[label].help, label
    mc_sub = next(s for s in at.subheader if s.value == "Monte Carlo Parameters")
    assert "Note: Returns and inflation must be Nominal" in mc_sub.proto.help
    assert not at.sidebar.caption


def test_monte_carlo_default_means_follow_ppp_slider():
    """Setting the slider to the historic value must reproduce the raw-history means (vols unchanged)."""
    from src.historic_returns import (
        HISTORIC_REAL_CHF_APPRECIATION,
        HISTORIC_RETURNS_GOLD_CHF,
        HISTORIC_RETURNS_NON_US_CHF,
        HISTORIC_RETURNS_US_CHF,
    )
    from src.simulation_engine import historic_lognormal_params

    def setup(at):
        slider = next(s for s in at.slider if s.label.startswith("Real CHF Appreciation"))
        slider.set_value(round(HISTORIC_REAL_CHF_APPRECIATION * 100, 2))

    at = _run(setup)
    assert not at.exception, [e.value for e in at.exception]
    inputs = {n.label: n for n in at.number_input}
    us_mean, us_vol = historic_lognormal_params(HISTORIC_RETURNS_US_CHF)
    exus_mean, exus_vol = historic_lognormal_params(HISTORIC_RETURNS_NON_US_CHF)
    gold_mean, gold_vol = historic_lognormal_params(HISTORIC_RETURNS_GOLD_CHF)
    assert inputs["US Stocks Nominal Mean (%)"].value == pytest.approx(round(us_mean * 100, 1))
    assert inputs["Non-US Stocks Nominal Mean (%)"].value == pytest.approx(round(exus_mean * 100, 1))
    assert inputs["Gold Nominal Mean (%)"].value == pytest.approx(round(gold_mean * 100, 1))
    assert inputs["Equities Volatility (%)"].value == pytest.approx(round((us_vol + exus_vol) / 2 * 100, 1))
    assert inputs["Gold Volatility (%)"].value == pytest.approx(round(gold_vol * 100, 1))
    # The PPP slider must be rendered before the Monte Carlo section so its value can drive the defaults.
    labels = [s.value for s in at.sidebar.subheader]
    assert labels.index("Currency / PPP Assumption") < labels.index("Monte Carlo Parameters")


def test_user_edited_mc_return_preserved_when_ppp_slider_moves():
    """Manually overriding US Stocks Nominal Mean (%) must survive subsequent PPP slider moves,
    while unedited Non-US and Gold means continue to follow the PPP slider."""
    from src.historic_returns import (
        HISTORIC_REAL_CHF_APPRECIATION,
        HISTORIC_RETURNS_GOLD_CHF,
        HISTORIC_RETURNS_NON_US_CHF,
    )
    from src.simulation_engine import historic_lognormal_params

    at = _start_fast()
    next(n for n in at.number_input if n.label == "US Stocks Nominal Mean (%)").set_value(7.0)
    at.run()
    slider = next(s for s in at.slider if s.label.startswith("Real CHF Appreciation"))
    slider.set_value(round(HISTORIC_REAL_CHF_APPRECIATION * 100, 2))
    at.run()

    assert not at.exception, [e.value for e in at.exception]
    inputs = {n.label: n for n in at.number_input}
    exus_mean, _ = historic_lognormal_params(HISTORIC_RETURNS_NON_US_CHF)
    gold_mean, _ = historic_lognormal_params(HISTORIC_RETURNS_GOLD_CHF)
    assert inputs["US Stocks Nominal Mean (%)"].value == pytest.approx(7.0)
    assert inputs["Non-US Stocks Nominal Mean (%)"].value == pytest.approx(round(exus_mean * 100, 1))
    assert inputs["Gold Nominal Mean (%)"].value == pytest.approx(round(gold_mean * 100, 1))

    # Returning the overridden input to the current PPP-calibrated default re-attaches it to the slider.
    from src.historic_returns import HISTORIC_RETURNS_US_CHF, ppp_adjusted_annual_returns
    raw_us_mean, _ = historic_lognormal_params(HISTORIC_RETURNS_US_CHF)
    ppp0_us_mean, _ = historic_lognormal_params(ppp_adjusted_annual_returns(HISTORIC_RETURNS_US_CHF, 0.0))
    at.sidebar.checkbox(key="safe_spending_enabled").set_value(False)
    at.sidebar.number_input(key="mc_ret_us_pct").set_value(round(raw_us_mean * 100, 1))
    at.run()
    next(s for s in at.slider if s.label.startswith("Real CHF Appreciation")).set_value(0.0)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.number_input(key="mc_ret_us_pct").value == pytest.approx(round(ppp0_us_mean * 100, 1))


def test_vanguard_bidirectional_sync_and_sidebar_modes():
    """Verify Annual Base Expenses <-> Target Withdrawal Rate sync, Threshold rebalancing,
    zero Pillar 3a accounts, and Retirement Age == 65."""
    at = _start_fast()
    initial_twr = next(n for n in at.number_input if n.label == "Target Withdrawal Rate (%)").value

    # Increasing Annual Base Expenses increases Target Withdrawal Rate (%)
    next(n for n in at.number_input if n.label == "Annual Base Expenses (CHF)").set_value(120_000)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    new_twr = next(n for n in at.number_input if n.label == "Target Withdrawal Rate (%)").value
    assert new_twr > initial_twr

    # Lowering Target Withdrawal Rate (%) back down updates Annual Base Expenses (CHF)
    next(n for n in at.number_input if n.label == "Target Withdrawal Rate (%)").set_value(2.50)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    synced_exp = next(n for n in at.number_input if n.label == "Annual Base Expenses (CHF)").value
    assert synced_exp < 120_000

    # Exercise Threshold rebalancing, 0 Pillar 3a accounts, and Retirement Age = 65
    next(s for s in at.selectbox if s.label == "Frequency").set_value("Threshold")
    next(n for n in at.number_input if n.label == "Number of Pillar 3a Accounts").set_value(0)
    next(n for n in at.number_input if n.label == "Retirement Age").set_value(65)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    p3a_bal = next(n for n in at.number_input if n.label == "Balance per Pillar 3a Account (CHF)")
    assert p3a_bal.disabled



# --------------------------------------------------------------------------- Austria (country switch)


def _select_austria(at):
    next(s for s in at.selectbox if s.label == "Country").set_value("Austria")


def test_app_runs_in_austria_mode():
    import json

    import numpy as np

    from src.historic_returns_eur import HISTORIC_AUSTRIAN_INFLATION, HISTORIC_REAL_EUR_APPRECIATION
    from src.tax_engine_at import HEALTH_SELF_INSURANCE_MONTHLY

    at = _run(_select_austria, safe_spending=True, fast_runs=False)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.title[0].value == "Austria Early Retirement Simulator"
    assert [h.value for h in at.main.header] == ["Historic Backtesting", "Historic Bootstrapping", "Monte Carlo"]
    # The Swiss-data stand-ins are disclosed prominently.
    assert any("1922–1957" in w.value and "Swiss" in w.value for w in at.warning)
    mc_help = next(s for s in at.sidebar.subheader if s.value == "Monte Carlo Parameters").help
    assert "(-0.03)" in mc_help  # gold / US equity coupling = EUR history, not the CHF 0.08

    inputs = {n.label: n for n in at.number_input}
    assert "Pillar 2 (Freizügigkeitskonto)" not in inputs
    assert "Number of Pillar 3a Accounts" not in inputs
    assert "Municipal Multiplier (Steuerfuss, %)" not in inputs
    assert "Taxable Liquid Wealth (EUR)" in inputs and "EUR Cash" in inputs
    assert inputs["Taxable Liquid Wealth (EUR)"].value == 3_250_000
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
    slider = next(s for s in at.slider if s.label.startswith("Real EUR Appreciation"))
    assert f"+{HISTORIC_REAL_EUR_APPRECIATION * 100:.2f}%" in slider.help

    # The first column holding charts is Historic Backtesting (the Year-0 Taxes row above has none).
    hist_column = next(col for col in at.columns if col.get("plotly_chart"))
    hist_charts = [json.loads(c.proto.spec) for c in hist_column.get("plotly_chart")]
    assert [t["name"] for t in hist_charts[1]["data"]] == ["Solvent (NW > 0)", "Above Target (50% Start NW)"]
    assert [t["name"] for t in hist_charts[2]["data"]] == ["Dividends", "Cash Interest", "State Pension", "Capital Sold", "Inflation-Adj Start"]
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


def test_switching_country_resets_country_defaults():
    at = _start_fast()
    _select_austria(at)
    at.run()
    assert next(n for n in at.number_input if n.label == "Taxable Liquid Wealth (EUR)").value == 3_250_000
    assert next(n for n in at.number_input if n.label == "EUR Cash Nominal Mean (%)").value == pytest.approx(2.0)
    next(s for s in at.selectbox if s.label == "Country").set_value("Switzerland (Zurich)")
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


def test_switching_country_keeps_a_custom_allocation_valid():
    # Regression: the cash allocation input's label contains the currency; without a stable key the
    # switch reset it to 10% while the other allocation inputs kept their values (sum != 100%).
    at = _start_fast()
    next(n for n in at.number_input if n.label == "US Stocks").set_value(45.0)
    next(n for n in at.number_input if n.label == "CHF Cash").set_value(15.0)
    at.run()
    assert not at.error, [e.value for e in at.error]
    _select_austria(at)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    inputs = {n.label: n for n in at.number_input}
    assert inputs["EUR Cash"].value == pytest.approx(15.0)
    assert inputs["US Stocks"].value == pytest.approx(45.0)
    # Liquid wealth is reset to the country default on purpose (CH excludes Pillar 2 / 3a).
    assert inputs["Taxable Liquid Wealth (EUR)"].value == 3_250_000


def test_austrian_health_insurance_input_reaches_the_simulation():
    def pre_pension_outflows(at):
        return [m.value for m in at.metric if m.label.startswith("Pre-Pension Outflow")]

    at = _start_fast()
    _select_austria(at)
    at.run()
    before = pre_pension_outflows(at)
    next(n for n in at.number_input if n.label.startswith("Health Self-Insurance")).set_value(83.49)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert next(n for n in at.number_input if n.label.startswith("Health Self-Insurance")).value == pytest.approx(83.49)
    after = pre_pension_outflows(at)
    assert len(before) == len(after) == 3 and all(b != a for b, a in zip(before, after))


def test_switching_country_keeps_a_custom_gold_allocation():
    # Regression: Gold's help text mentions the gold ETC only in Austria; without a stable key the
    # changed help gave the widget a new identity and reset it to 3% (sum != 100%, app stopped).
    # Same for the Bitcoin mean, whose help names the currency.
    at = _start_fast()
    next(n for n in at.number_input if n.label == "US Stocks").set_value(43.0)
    next(n for n in at.number_input if n.label == "Gold").set_value(10.0)
    next(n for n in at.number_input if n.label == "Bitcoin").set_value(7.0)
    next(n for n in at.number_input if n.label == "Bitcoin Nominal Mean (%)").set_value(10.0)
    at.run()
    assert not at.error, [e.value for e in at.error]
    _select_austria(at)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    inputs = {n.label: n for n in at.number_input}
    assert inputs["Gold"].value == pytest.approx(10.0)
    assert inputs["US Stocks"].value == pytest.approx(43.0)
    assert inputs["Bitcoin Nominal Mean (%)"].value == pytest.approx(10.0)


def test_identical_charts_in_two_columns_do_not_crash():
    # Regression: with 0% target and low expenses every engine reaches 100% survival, so two columns
    # produced byte-identical charts and keyless st.plotly_chart raised StreamlitDuplicateElementId.
    def setup(at):
        next(n for n in at.number_input if n.label.startswith("Target Ending NW")).set_value(0.0)
        next(n for n in at.number_input if n.label.startswith("Annual Base Expenses")).set_value(50_000)

    at = _run(setup)
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.get("plotly_chart")) == 21


def test_tax_hover_breakdown_sums_to_the_median_total():
    # Regression: separate medians per component (all-or-nothing Regelbesteuerungsoption) could show
    # income tax and KESt both as 0 while the median total was ~28k EUR.
    import json
    import re

    def setup(at):
        _select_austria(at)
        next(s for s in at.selectbox if s.label == "Frequency").set_value("Yearly")
        next(s for s in at.selectbox if s.label == "Spending Model").set_value("Static")

    at = _run(setup)
    assert not at.exception, [e.value for e in at.exception]
    charts = at.get("plotly_chart")
    assert len(charts) == 21
    for idx in (3, 10, 17):  # Annual Withdrawal Breakdown of each engine column
        taxes_bar = json.loads(charts[idx].proto.spec)["data"][1]
        assert taxes_bar["name"] == "Taxes Paid (50th Pct)"
        y = taxes_bar["y"]
        if isinstance(y, dict):
            import base64

            import numpy as np

            y = np.frombuffer(base64.b64decode(y["bdata"]), dtype=y["dtype"])
        for total, text in zip(y, taxes_bar["customdata"]):
            parts = [float(v.replace(",", "")) for v in re.findall(r": ([\d,]+) EUR", text)]
            assert len(parts) == 3
            assert sum(parts) == pytest.approx(float(total), abs=2.0)


def test_year_0_taxes_safe_spending_and_effective_tax_rate_in_switzerland():
    at = _run()
    assert not at.exception, [e.value for e in at.exception]
    metrics = {}
    for m in at.metric:
        metrics.setdefault(m.label, []).append(m)
    assert len(metrics["Highest Safe Spending (95%)"]) == 3
    assert all(m.value.endswith("CHF") and "vs. current" in m.proto.delta for m in metrics["Highest Safe Spending (95%)"])
    assert len(metrics["Effective Tax Rate (Lifetime)"]) == 3
    assert all("DA-1" in m.proto.help for m in metrics["Effective Tax Rate (Lifetime)"])
    for label in ("Annual Taxes (Year 0)", "Effective Tax Rate (Year 0)", "Gross Withdrawal Rate (Year 0)"):
        assert len(metrics[label]) == 1
    assert "Capital Withdrawal Tax (Day 1)" not in metrics  # no Pillar payout on Day 1 at age 40
    assert "US withholding tax" in metrics["Annual Taxes (Year 0)"][0].proto.help
    us = metrics["US Withholding (Year 0)"][0]
    assert us.value.endswith("CHF") and us.proto.delta.startswith("DA-1 credit")
    wht = next(s for s in at.selectbox if s.label == "US Dividend Withholding Tax")
    assert wht.value.startswith("US-domiciled")


def test_day_1_capital_withdrawal_tax_is_shown_when_retiring_at_65():
    from src.tax_engine import calculate_capital_withdrawal_tax

    def setup(at):
        next(c for c in at.checkbox if c.label == "Find Highest Safe Spending").uncheck()
        next(n for n in at.number_input if n.label == "Retirement Age").set_value(65)

    at = _run(setup)
    assert not at.exception, [e.value for e in at.exception]
    day_1 = next(m for m in at.metric if m.label == "Capital Withdrawal Tax (Day 1)")
    # Default pensions: Pillar 2 450k + 5 x 20k Pillar 3a, all paid out on Day 1 at 65.
    assert day_1.value == f"{calculate_capital_withdrawal_tax(550_000.0):,.0f} CHF"
    assert [h.value for h in at.main.header] == ["Historic Backtesting", "Historic Bootstrapping", "Monte Carlo"]


def test_us_withholding_options_change_year_0_taxes():
    def year_0_taxes(at):
        value = next(m.value for m in at.metric if m.label == "Annual Taxes (Year 0)")
        return float(value.replace(" CHF", "").replace(",", ""))

    def choose(option):
        def setup(at):
            next(s for s in at.selectbox if s.label == "US Dividend Withholding Tax").set_value(option)
            next(c for c in at.checkbox if c.label == "Find Highest Safe Spending").uncheck()
        return setup

    ignore = _run(choose("Ignore US withholding tax"))
    da1 = _run(choose("US-domiciled (15% withheld, DA-1 credit)"))
    ireland = _run(choose("Ireland-domiciled ETF (15% lost in the fund)"))
    for at in (ignore, da1, ireland):
        assert not at.exception, [e.value for e in at.exception]
    assert next(m.value for m in ignore.metric if m.label == "US Withholding (Year 0)") == "Ignored"
    assert year_0_taxes(ignore) < year_0_taxes(da1) < year_0_taxes(ireland)
    assert "after the DA-1 credit" in next(m for m in da1.metric if m.label == "Annual Taxes (Year 0)").proto.help
    assert "after the DA-1 credit" not in next(m for m in ignore.metric if m.label == "Annual Taxes (Year 0)").proto.help
    assert "after the DA-1 credit" not in next(m for m in ireland.metric if m.label == "Annual Taxes (Year 0)").proto.help
    # Switched off: no search, no metric.
    assert not any(m.label.startswith("Highest Safe Spending") for m in da1.metric)


def test_austria_has_no_us_withholding_input():
    at = _run(_select_austria, safe_spending=True, fast_runs=False)
    assert not at.exception, [e.value for e in at.exception]
    assert not any(s.label == "US Dividend Withholding Tax" for s in at.selectbox)
    labels = [m.label for m in at.metric]
    assert "US Withholding (Year 0)" not in labels
    assert "Annual Taxes (Year 0)" in labels
    assert sum(1 for label in labels if label == "Highest Safe Spending (95%)") == 3


def test_country_only_inputs_survive_a_round_trip():
    # Streamlit drops the state of a widget that is not rendered; inputs shown in only one country
    # are re-assigned in Session State on every run so they keep their values while hidden.
    option = "Ireland-domiciled ETF (15% lost in the fund)"

    def number(label):
        return next(n for n in at.number_input if n.label.startswith(label))

    def select_country(label):
        next(s for s in at.selectbox if s.label == "Country").set_value(label)
        at.run()

    at = _start_fast()
    next(s for s in at.selectbox if s.label == "US Dividend Withholding Tax").set_value(option)
    number("Pillar 2").set_value(300_000)
    number("Number of Pillar 3a").set_value(3)
    number("Municipal Multiplier").set_value(100.0)
    at.run()
    select_country("Austria")
    number("Health Self-Insurance").set_value(400.0)
    at.run()
    select_country("Switzerland (Zurich)")
    assert not at.exception, [e.value for e in at.exception]
    assert not at.warning, [w.value for w in at.warning]  # no "default value and Session State" warning
    assert next(s for s in at.selectbox if s.label == "US Dividend Withholding Tax").value == option
    assert number("Pillar 2").value == 300_000
    assert number("Number of Pillar 3a").value == 3
    assert number("Municipal Multiplier").value == pytest.approx(100.0)
    us = next(m for m in at.metric if m.label == "US Withholding (Year 0)")
    assert us.proto.delta == ""  # no DA-1 credit for an Ireland-domiciled ETF
    select_country("Austria")
    assert number("Health Self-Insurance").value == pytest.approx(400.0)


def test_safe_spending_cache_hits_when_expenses_change(monkeypatch):
    """Editing Annual Base Expenses must hit `_safe_spending_cached` and keep Highest Safe Spending unchanged."""
    import src.safe_spending as safe_spending_mod

    orig = safe_spending_mod.find_highest_safe_spending
    calls = []

    def spy(*args, **kwargs):
        calls.append(args[0].annual_base_expenses)
        return orig(*args, **kwargs)

    monkeypatch.setattr(safe_spending_mod, "find_highest_safe_spending", spy)

    at = AppTest.from_file(APP_FILE, default_timeout=APP_TIMEOUT_S)
    at.run()
    # Ignore any cold-cache calls during the initial bootstrap rerun so the test passes in isolation.
    calls.clear()
    # Use a unique seed and 100 runs so the first search misses any prior test's cache.
    _configure_fast(at, safe_spending=True, fast_runs=True)
    next(n for n in at.sidebar.number_input if n.label == "Random Seed").set_value(777)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    before_vals = [m.value for m in at.metric if m.label == "Highest Safe Spending (95%)"]
    assert len(before_vals) == 3
    calls_after_first = len(calls)
    assert calls_after_first == 3

    # Changing Annual Base Expenses under Vanguard Dynamic must reuse the cached safe-spending results.
    at.sidebar.number_input(key="annual_expenses").set_value(115_000)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    after_vals = [m.value for m in at.metric if m.label == "Highest Safe Spending (95%)"]
    assert after_vals == before_vals
    assert len(calls) == calls_after_first

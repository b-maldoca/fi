import numpy as np
import pytest

from src.metrics import (
    OUTCOME_DEPLETED,
    OUTCOME_FAILED,
    OUTCOME_NEVER_BREACHED,
    OUTCOME_RECOVERED,
    RICH_MULTIPLE,
    annual_effective_tax_rate,
    annual_income_tax_rate,
    beginning_of_year_withdrawal_rate,
    classify_outcome,
    classify_path_outcomes,
    compute_success_mask,
    compute_survival_curves,
    cumulative_inflation,
    effective_tax_rate,
    first_depletion_year,
    first_shortfall_year,
    format_depletion_label,
    format_shortfall_label,
    funded_outflows,
    min_real_net_worth,
    path_year_statement,
    real_final_net_worth,
    representative_path_indices,
    summarize_failure_timing,
    worst_path_order,
    years_in_shortfall,
)


def test_cumulative_inflation_clamps_extreme_deflation_like_engine():
    inf = np.array([[0.10, -2.0, 0.0]])
    # -200% is clamped to a 0.01 step, matching run_simulation's np.maximum(0.01, 1 + inf)
    assert np.allclose(cumulative_inflation(inf), [[1.10, 0.011, 0.011]])


def test_success_mask_uses_each_runs_own_price_level():
    # Two runs end with the same nominal wealth, but run 1 had 2x cumulative inflation,
    # so it needs twice the nominal balance to meet the same real target.
    final = np.array([150.0, 150.0])
    inf = np.array([[0.0, 0.0], [1.0, 0.0]])  # price levels 1.0 and 2.0
    assert compute_success_mask(final, 100.0, inf, 100.0).tolist() == [True, False]


def test_success_mask_zero_pct_means_survival():
    final = np.array([0.0, 1.0, -5.0])
    inf = np.zeros((3, 4))
    assert compute_success_mask(final, 1_000.0, inf, 0.0).tolist() == [False, True, False]


def test_real_final_net_worth_deflates_per_run():
    final = np.array([200.0, 300.0])
    inf = np.array([[1.0], [0.5]])
    assert np.allclose(real_final_net_worth(final, inf), [100.0, 200.0])


def test_classify_outcome_uses_median_of_real_values():
    initial = 100.0
    final = np.array([100.0, 400.0, 1_000.0])
    # Run 1 had 4x inflation, so its real value is 100. Real values: [100, 100, 1000].
    inf = np.array([[0.0], [3.0], [0.0]])
    # The old logic compared the nominal median (400) with 3x the *median* price level
    # (1.0) and reported RICH, although the median run is only 1x real.
    assert classify_outcome(final, initial, inf) == "DEAD"
    assert classify_outcome(final, initial, inf, success_pct=50.0) == "DEAD"
    # Median real final NW is 100.0 (100% of initial): <= 100% criterion is SHORTFALL, > 99% is DEAD
    assert classify_outcome(final, initial, inf, success_pct=100.0) == "SHORTFALL"
    assert classify_outcome(final, initial, inf, success_pct=150.0) == "SHORTFALL"
    assert classify_outcome(final, initial, inf, success_pct=99.0) == "DEAD"
    assert classify_outcome(final * 10, initial, inf, success_pct=50.0) == "RICH"
    assert classify_outcome(np.array([-1.0, 0.0, 5.0]), initial, np.zeros((3, 1)), success_pct=50.0) == "BROKE"
    # Boundary: exactly RICH_MULTIPLE x counts as RICH (when above success_pct)
    assert classify_outcome(np.full(3, RICH_MULTIPLE * initial), initial, np.zeros((3, 1)), success_pct=50.0) == "RICH"
    # Even-N edge case: nominal median (-15) <= 0, but per-run real values are [+20, -5] -> median real +7.5 > 5.0 target
    assert classify_outcome(np.array([20.0, -50.0]), 10.0, np.array([[0.0], [9.0]]), success_pct=50.0) == "DEAD"


def test_classify_outcome_counts_depleted_then_refilled_as_broke():
    initial = 100.0
    # All 3 runs deplete in Year 1 then are refilled by state pension to 5x initial wealth.
    nw_hist = np.array([
        [0.0, -10.0, -5.0],
        [500.0, 500.0, 500.0],
    ])
    inf = np.zeros((3, 2))
    assert classify_outcome(nw_hist[-1, :], initial, inf, success_pct=50.0, net_worth_history=nw_hist) == "BROKE"
    # Only 1 of 3 runs depleted and refilled to 5x; the other 2 survived at 1.5x -> median is 1.5x (DEAD).
    mixed = np.array([
        [-10.0, 120.0, 130.0],
        [500.0, 150.0, 150.0],
    ])
    assert classify_outcome(mixed[-1, :], initial, inf, success_pct=50.0, net_worth_history=mixed) == "DEAD"


def test_beginning_of_year_withdrawal_rate():
    history = {
        'initial_net_worth': 1_000.0,
        'net_worth': np.array([
            [900.0, -50.0],
            [850.0, -100.0],
        ]),
        'expenses_paid': np.array([
            [80.0, 40.0],
            [70.0, 40.0],
        ]),
        'taxes_paid': np.array([
            [20.0, 10.0],
            [20.0, 10.0],
        ]),
        'income_ahv': np.array([
            [0.0, 0.0],
            [45.0, 60.0],
        ]),
    }
    wr = beginning_of_year_withdrawal_rate(history)
    # Year 0: BOY NW = initial_net_worth = 1000 for both runs -> [100/1000 = 10%, 50/1000 = 5%].
    # Year 1: Run 0 net outflow = max(0, 90 - 45) = 45, BOY NW = 900 -> 45 / 900 = 5%.
    #         Run 1 net outflow = max(0, 50 - 60) = 0, BOY NW = max(-50, 1) = 1 -> 0%.
    assert np.allclose(wr, [[10.0, 5.0], [5.0, 0.0]])

    # Fallback when `initial_net_worth` and `income_ahv` are omitted (e.g. minimal dict):
    minimal = {
        'net_worth': np.array([[900.0, -50.0]]),
        'expenses_paid': np.array([[80.0, 40.0]]),
        'taxes_paid': np.array([[20.0, 10.0]]),
    }
    assert np.allclose(beginning_of_year_withdrawal_rate(minimal), [[10.0, 5_000.0]])

    # Only paid amounts count: a depleted run that could fund 30 of its 100 target shows 30 / 200,
    # not 100 / 200; a fully unfunded year shows 0%, not the unpaid target over the 1.0 floor.
    depleted = {
        'initial_net_worth': 200.0,
        'net_worth': np.array([[-70.0], [-170.0]]),
        'expenses_paid': np.array([[80.0], [80.0]]),
        'taxes_paid': np.array([[20.0], [20.0]]),
        'unfunded_deficit': np.array([[70.0], [100.0]]),
    }
    assert np.allclose(beginning_of_year_withdrawal_rate(depleted), [[15.0], [0.0]])


def test_first_depletion_year_and_format_label():
    # 3 years (ages 40, 41, 42 for start_age=40), 4 runs:
    # Run 0: never depletes
    # Run 1: depletes in year 1 (index 0, Age 40)
    # Run 2: depletes in year 3 (index 2, Age 42)
    # Run 3: liquid depletes in year 2 (index 1, Age 41), total NW never depletes
    nw = np.array([
        [100.0, 0.0, 80.0, 50.0],
        [90.0, -10.0, 30.0, 40.0],
        [80.0, -20.0, -5.0, 30.0],
    ])
    liq = np.array([
        [100.0, 0.0, 80.0, 10.0],
        [90.0, -10.0, 30.0, -2.0],
        [80.0, -20.0, -5.0, 30.0],
    ])
    dep_yr = first_depletion_year(nw)
    liq_yr = first_depletion_year(liq)
    assert np.isnan(dep_yr[0]) and np.isnan(dep_yr[3])
    assert dep_yr[1] == 1.0 and dep_yr[2] == 3.0
    assert liq_yr[3] == 2.0

    assert format_depletion_label(0, dep_yr, liq_yr, 40) == "Survived"
    assert format_depletion_label(1, dep_yr, liq_yr, 40) == "Age 40 (Yr 1)"
    assert format_depletion_label(2, dep_yr, liq_yr, 40) == "Age 42 (Yr 3)"
    assert format_depletion_label(3, dep_yr, liq_yr, 40) == "Liq Age 41 (Yr 2)"


def test_summarize_failure_timing_and_survival_curves():
    # 3 years (ages 60, 61, 62), 4 runs, start_age = 60, initial_net_worth = 100, target = 50% (50 CHF real)
    # Run 0: ends at 80 (Success)
    # Run 1: ends at 30, never <= 0 (Target Shortfall)
    # Run 2: depletes in year 1 (Age 60, pre-65), ends at -20 (Depleted)
    # Run 3: depletes in year 3 (Age 62), liquid depletes in year 2 (Age 61)
    history = {
        "net_worth": np.array([
            [90.0, 70.0, 0.0, 60.0],
            [85.0, 45.0, -10.0, 20.0],
            [80.0, 30.0, -20.0, -5.0],
        ]),
        "liquid_assets": np.array([
            [90.0, 70.0, 0.0, 20.0],
            [85.0, 45.0, -10.0, 0.0],
            [80.0, 30.0, -20.0, -5.0],
        ]),
        "initial_net_worth": 100.0,
    }
    inf = np.zeros((4, 3))

    stats = summarize_failure_timing(history, inf, success_pct=50.0, start_age=60)
    assert stats["depletion_rate_pct"] == pytest.approx(50.0)
    assert stats["shortfall_rate_pct"] == pytest.approx(25.0)
    assert stats["pre_65_depletion_rate_pct"] == pytest.approx(50.0)
    assert stats["earliest_depletion_age"] == pytest.approx(60.0)
    assert stats["earliest_depletion_year"] == 1
    assert stats["median_depletion_age"] == pytest.approx(61.0)
    assert stats["median_depletion_year"] == pytest.approx(2.0)

    curves = compute_survival_curves(history, inf, success_pct=50.0)
    # Year 1: runs 0, 1, 3 solvent (75%); Year 2: 0, 1, 3 NW-solvent (75%) but only 0, 1 liquid-solvent (50%); Year 3: 0, 1 solvent (50%)
    assert np.allclose(curves["solvent_pct"], [75.0, 75.0, 50.0])
    assert np.allclose(curves["liquid_solvent_pct"], [75.0, 50.0, 50.0])
    # Above 50 CHF target: Year 1: runs 0, 1, 3 (75%); Year 2: only run 0 (25%); Year 3: only run 0 (25%)
    assert np.allclose(curves["above_target_pct"], [75.0, 25.0, 25.0])


def test_age_64_bridge_depletion_and_post_bankruptcy_ahv_recovery_partition():
    # Start at age 64 (2 years: Age 64 pre-AHV, Age 65 AHV + Pillar 2):
    # Run 0: liquid depletes during Age 64 (-30k) while Pillar 2 keeps total NW > 0 (+470k) -> pre-65 liquid depletion!
    # Run 1: total NW depletes during Age 64 (-5k), then recovers via generous AHV at Age 65 (+60k > 50k target) -> MUST count as Depleted, NOT Success!
    history = {
        "net_worth": np.array([
            [470.0, -5.0],
            [450.0, 60.0],
        ]),
        "liquid_assets": np.array([
            [-30.0, -5.0],
            [450.0, 60.0],
        ]),
        "initial_net_worth": 100.0,
    }
    inf = np.zeros((2, 2))
    success_mask = compute_success_mask(history["net_worth"][-1, :], 100.0, inf, 50.0, net_worth_history=history["net_worth"])
    assert success_mask.tolist() == [True, False]

    stats = summarize_failure_timing(history, inf, success_pct=50.0, start_age=64)
    # Both runs depleted liquid wealth during Age 64 (< 65)!
    assert stats["pre_65_depletion_rate_pct"] == pytest.approx(100.0)
    assert format_depletion_label(0, stats["depletion_years"], stats["liquid_depletion_years"], 64) == "Liq Age 64 (Yr 1)"
    assert format_depletion_label(1, stats["depletion_years"], stats["liquid_depletion_years"], 64) == "Age 64 (Yr 1)"
    # Partition identity: Success (50%) + Depletion (50%) + Final Shortfall (0%) == 100%
    assert (np.mean(success_mask) * 100.0 + stats["depletion_rate_pct"] + stats["shortfall_rate_pct"]) == pytest.approx(100.0)

    curves = compute_survival_curves(history, inf, success_pct=50.0)
    assert np.all(curves["above_target_pct"] <= curves["solvent_pct"])
    assert curves["above_target_pct"][-1] == pytest.approx(50.0)


def test_first_shortfall_year_and_format_label():
    # 3 years (ages 40, 41, 42), 3 runs. NW_0 = 100, success_pct = 50%
    # No inflation -> target is 50.0 every year.
    # Run 0: stays above 50 (80, 70, 60) -> Never
    # Run 1: breaches target in year 2 (60, 45, 30) -> Year 2 (Age 41)
    # Run 2: breaches target in year 1 (40, 30, 20) -> Year 1 (Age 40)
    nw = np.array([
        [80.0, 60.0, 40.0],
        [70.0, 45.0, 30.0],
        [60.0, 30.0, 20.0],
    ])
    inf = np.zeros((3, 3))
    sf_yr = first_shortfall_year(nw, 100.0, inf, 50.0)
    assert np.isnan(sf_yr[0])
    assert sf_yr[1] == 2.0
    assert sf_yr[2] == 1.0

    assert format_shortfall_label(0, sf_yr, 40) == "Never"
    assert format_shortfall_label(1, sf_yr, 40) == "Age 41 (Yr 2)"
    assert format_shortfall_label(2, sf_yr, 40) == "Age 40 (Yr 1)"


def _severity_history():
    # 4 years, 7 runs, NW_0 = 100, no inflation, 50% criterion -> target 50 every year.
    # Run 0: depletes in year 3                          -> Depleted (dep yr 3)
    # Run 1: depletes in year 2                          -> Depleted (dep yr 2)
    # Run 2: never depletes, ends at 40                  -> Failed (final 40)
    # Run 3: never depletes, ends at 20                  -> Failed (final 20)
    # Run 4: 1 year below target, ends at 90             -> Recovered (1 yr)
    # Run 5: 3 years below target, ends at 80            -> Recovered (3 yrs)
    # Run 6: always above target, ends at 60             -> Never breached
    nw = np.array([
        [60.0, 40.0, 45.0, 30.0, 45.0, 40.0, 70.0],
        [30.0, -5.0, 45.0, 30.0, 60.0, 30.0, 65.0],
        [-1.0, -9.0, 45.0, 25.0, 70.0, 40.0, 62.0],
        [-3.0, 5.0, 40.0, 20.0, 90.0, 80.0, 60.0],
    ])
    return {"net_worth": nw, "initial_net_worth": 100.0}, np.zeros((7, 4))


def test_years_in_shortfall_and_min_real_net_worth():
    history, inf = _severity_history()
    assert list(years_in_shortfall(history["net_worth"], 100.0, inf, 50.0)) == [3, 4, 4, 4, 1, 3, 0]
    assert np.allclose(min_real_net_worth(history["net_worth"], inf), [-3.0, -9.0, 40.0, 20.0, 45.0, 30.0, 60.0])
    # Real values are deflated by each run's own price level.
    inf2 = np.array([[0.0, 1.0]])
    assert np.allclose(min_real_net_worth(np.array([[100.0], [150.0]]), inf2), [75.0])


def test_classify_path_outcomes_and_worst_path_order():
    history, inf = _severity_history()
    outcomes = classify_path_outcomes(history, inf, 50.0)
    assert list(outcomes) == [
        OUTCOME_DEPLETED, OUTCOME_DEPLETED, OUTCOME_FAILED, OUTCOME_FAILED,
        OUTCOME_RECOVERED, OUTCOME_RECOVERED, OUTCOME_NEVER_BREACHED,
    ]
    # Depleted by earliest depletion year, Failed by lowest final real NW,
    # Recovered by most years in shortfall, then Never breached.
    assert list(worst_path_order(history, inf, 50.0)) == [1, 0, 3, 2, 5, 4, 6]
    assert list(worst_path_order(history, inf, 50.0, outcomes=outcomes)) == [1, 0, 3, 2, 5, 4, 6]


def test_worst_path_order_respects_configurable_criterion():
    history, inf = _severity_history()
    # At a 0% criterion only depletion counts as a breach; everything else is "Never breached".
    outcomes = classify_path_outcomes(history, inf, 0.0)
    assert list(outcomes[2:]) == [OUTCOME_NEVER_BREACHED] * 5
    assert list(worst_path_order(history, inf, 0.0)) == [1, 0, 3, 2, 6, 5, 4]


def test_worst_path_order_tie_breaks_by_final_real_within_groups():
    # Two Depleted runs tying on Yr 1 depletion (-20 vs -5 final), and two Recovered runs tying on 1 yr shortfall (70 vs 90 final).
    nw = np.array([
        [-1.0, -1.0, 40.0, 40.0],
        [-5.0, -20.0, 90.0, 70.0],
    ])
    inf = np.zeros((4, 2))
    order = worst_path_order({"net_worth": nw, "initial_net_worth": 100.0}, inf, 50.0)
    assert list(order) == [1, 0, 3, 2]


def test_funded_outflows_exclude_unpaid_amounts_of_depleted_runs():
    history = {
        "expenses_paid": np.array([[60_000.0], [60_000.0], [60_000.0]]),
        "taxes_paid": np.array([[1_000.0], [1_000.0], [1_000.0]]),
        # Year 1 only part of the expenses is unpaid; year 2 nothing at all is paid.
        "unfunded_deficit": np.array([[0.0], [20_000.0], [61_000.0]]),
    }
    exp, tax = funded_outflows(history)
    np.testing.assert_allclose(exp[:, 0], [60_000.0, 40_000.0, 0.0])
    np.testing.assert_allclose(tax[:, 0], [1_000.0, 1_000.0, 0.0])
    # Without a deficit key nothing changes.
    exp2, tax2 = funded_outflows({k: v for k, v in history.items() if k != "unfunded_deficit"})
    np.testing.assert_allclose(exp2, history["expenses_paid"])
    np.testing.assert_allclose(tax2, history["taxes_paid"])


def test_annual_effective_and_income_tax_rates():
    # Switzerland-style history: income_tax is after DA-1 credit; wealth_tax, ahv_contributions and
    # us_withholding_tax are excluded from annual_income_tax_rate but included in annual_effective_tax_rate.
    ch_history = {
        "expenses_paid": np.array([[80_000.0, 50_000.0], [80_000.0, 50_000.0]]),
        "taxes_paid": np.array([[20_000.0, 10_000.0], [25_000.0, 10_000.0]]),
        # Run 1 is completely unfunded in year 1 (depleted portfolio -> 0% effective withdrawal tax rate).
        "unfunded_deficit": np.array([[0.0, 0.0], [0.0, 60_000.0]]),
        "tax_components": {
            "income_tax": np.array([[0.0, 1_500.0], [4_400.0, 0.0]]),
            "wealth_tax": np.array([[10_000.0, 5_000.0], [18_600.0, 5_000.0]]),
            "ahv_contributions": np.array([[8_000.0, 3_500.0], [0.0, 5_000.0]]),
            "us_withholding_tax": np.array([[2_000.0, 0.0], [2_000.0, 0.0]]),
        },
        "tax_details": {
            "taxable_income": np.array([[0.0, 15_000.0], [44_000.0, 0.0]]),
        },
    }
    np.testing.assert_allclose(
        annual_effective_tax_rate(ch_history),
        [[20.0, 10_000.0 / 60_000.0 * 100.0], [25_000.0 / 105_000.0 * 100.0, 0.0]],
    )
    np.testing.assert_allclose(annual_income_tax_rate(ch_history), [[0.0, 10.0], [10.0, 0.0]])

    # Austria-style history: run 0 uses Regelbesteuerungsoption (kest=0), run 1 uses flat 27.5% KESt (income_tax=0).
    at_history = {
        "expenses_paid": np.array([[40_000.0, 100_000.0]]),
        "taxes_paid": np.array([[10_976.0, 61_783.0]]),
        "tax_components": {
            "income_tax": np.array([[4_193.0, 0.0]]),
            "kest": np.array([[0.0, 55_000.0]]),
            "health_insurance": np.array([[6_783.0, 6_783.0]]),
        },
        "tax_details": {
            "taxable_income": np.array([[30_000.0, 200_000.0]]),
        },
    }
    np.testing.assert_allclose(annual_income_tax_rate(at_history), [[4_193.0 / 30_000.0 * 100.0, 27.5]])

    # Minimal dict fallback when tax_details / tax_components are omitted.
    np.testing.assert_allclose(annual_income_tax_rate({"expenses_paid": np.array([[50.0]])}), [[0.0]])

    # Regression: IEEE-754 cancellation when `deficit == float(expenses + taxes)` (`51005.0 + 540.653`)
    # must not leave a ~1.6e-12 tax residual that divides by itself to produce a 100% effective tax rate.
    exp_due = np.array([[51_005.0]])
    tax_due = np.array([[540.653]])
    unfunded = {
        "expenses_paid": exp_due,
        "taxes_paid": tax_due,
        "unfunded_deficit": exp_due + tax_due,
    }
    np.testing.assert_array_equal(annual_effective_tax_rate(unfunded), [[0.0]])
    np.testing.assert_array_equal(effective_tax_rate(unfunded, np.zeros((1, 1))), [0.0])


def test_representative_path_indices_and_year_statement():
    history, inf = _severity_history()
    reps = representative_path_indices(history, inf, 50.0)
    # Run 1 depleted earliest (Yr 2) -> worst; Run 4 ends highest (90) -> best.
    assert reps["worst"] == 1
    assert reps["best"] == 4
    assert reps["p10"] in range(7) and reps["p50"] in range(7) and reps["p90"] in range(7)

    # Full single-path statement in real vs nominal mode with inflation, taxes, fees, and status transitions.
    stmt_hist = {
        "initial_net_worth": 1_000.0,
        "net_worth": np.array([[990.0], [-20.0]]),
        "liquid_assets": np.array([[890.0], [-20.0]]),
        "pillar_2": np.array([[100.0], [0.0]]),
        "pillar_3a": np.array([[0.0], [0.0]]),
        "expenses_paid": np.array([[100.0], [110.0]]),
        "taxes_paid": np.array([[22.0], [15.0]]),
        "unfunded_deficit": np.array([[0.0], [50.0]]),
        "fees_paid": np.array([[5.5], [0.0]]),
        "income_dividends": np.array([[11.0], [0.0]]),
        "income_interest": np.array([[2.2], [0.0]]),
        "income_ahv": np.array([[0.0], [33.0]]),
        "below_watermark": np.array([[True], [True]]),
        "tax_components": {
            "income_tax": np.array([[11.0], [5.0]]),
            "wealth_tax": np.array([[5.5], [0.0]]),
        },
    }
    inf2 = np.array([[0.10, 0.10]])  # cum CPI: [1.10, 1.21]

    real_s = path_year_statement(stmt_hist, inf2, 0, start_age=64, real=True, start_calendar_year=1966)
    nom_s = path_year_statement(stmt_hist, inf2, 0, start_age=64, real=False)

    assert list(real_s["age"]) == [64, 65]
    assert list(real_s["year"]) == [1966, 1967]
    assert list(nom_s["year"]) == [1, 2]
    assert list(real_s["status"]) == ["Below Watermark", "Depleted"]
    # Real continuity: Year 1 Start NW == Year 0 End NW (990 / 1.10 = 900.0).
    np.testing.assert_allclose(real_s["start_nw"], [1_000.0, 900.0])
    np.testing.assert_allclose(real_s["end_nw"], [900.0, -20.0 / 1.21])
    np.testing.assert_allclose(nom_s["start_nw"], [1_000.0, 990.0])
    np.testing.assert_allclose(real_s["fees"], [5.0, 0.0])
    # Residual capital withdrawal tax in year 0: (22 - 11 - 5.5) / 1.10 = 5.0.
    np.testing.assert_allclose(real_s["tax_capital_withdrawal_tax"], [5.0, 10.0 / 1.21])
    # Year 1 funded expenses: (110 - 50) / 1.21; funded taxes: 15 / 1.21.
    np.testing.assert_allclose(real_s["expenses"], [100.0 / 1.10, 60.0 / 1.21])
    np.testing.assert_allclose(real_s["taxes"], [22.0 / 1.10, 15.0 / 1.21])
    assert np.isfinite(real_s["withdrawal_rate_pct"][0])

    # Years starting insolvent/depleted (start_nw <= 0) mask withdrawal_rate_pct to NaN instead of dividing by 1.0.
    depleted_hist = {
        "initial_net_worth": 100.0,
        "net_worth": np.array([[-50.0], [-10.0]]),
        "expenses_paid": np.array([[150.0], [0.0]]),
        "taxes_paid": np.array([[0.0], [500.0]]),
        "unfunded_deficit": np.array([[50.0], [0.0]]),
    }
    dep_s = path_year_statement(depleted_hist, np.zeros((1, 2)), 0, start_age=64, real=True)
    assert np.isfinite(dep_s["withdrawal_rate_pct"][0])
    assert np.isnan(dep_s["withdrawal_rate_pct"][1])

import numpy as np

from src.tax_engine import (
    calculate_income_tax,
    calculate_wealth_tax,
    calculate_capital_withdrawal_tax,
    calculate_ahv_non_worker
)

def test_income_tax():
    incomes = np.array([0, 20_000, 100_000])
    # For 0 income, tax should be 0
    tax = calculate_income_tax(incomes, cantonal_multiplier=1.0, municipal_multiplier=1.19)
    assert tax[0] == 0
    # For 20k, it should be small
    assert tax[1] > 0
    # For 100k, it should be significantly larger
    assert tax[2] > tax[1]
    
def test_wealth_tax():
    wealth = np.array([0, 81_000, 81_001, 1_000_000])
    tax = calculate_wealth_tax(wealth, cantonal_multiplier=1.0, municipal_multiplier=1.19)
    assert tax[0] == 0
    assert tax[1] == 0  # Exactly at 2026 § 47 Abs. 1 StG ZH 81k threshold (tax-free)
    assert tax[2] > 0   # 81_001 should trigger tax
    assert tax[3] > 0   # 1M should trigger tax

def test_ahv():
    wealth = np.array([100_000, 1_000_000, 10_000_000])
    ahv = calculate_ahv_non_worker(wealth)
    assert ahv[0] == 556.5    # Min contribution (530 + 5% SVA Zürich admin fee)
    assert ahv[1] > 556.5     # Mid contribution
    assert ahv[2] == 27_825.0 # Max contribution cap (26,500 + 5% admin fee)

def test_ahv_precise():
    import pytest
    # Test specific values from the 2025/2026 Merkblatt 2.03 table (base and +5% SVA Zürich admin fee)
    wealths = np.array([
        349_999, 350_000, 400_000, 500_000, 1_000_000,
        1_750_000, 1_800_000, 2_000_000, 3_000_000, 8_900_000, 8_950_000, 9_000_000,
    ])
    expected_base = np.array([
        530.0, 636.0, 742.0, 954.0, 2_014.0,
        3_604.0, 3_763.0, 4_399.0, 7_579.0, 26_341.0, 26_500.0, 26_500.0,
    ])
    np.testing.assert_allclose(calculate_ahv_non_worker(wealths, admin_fee_rate=0.0), expected_base)
    np.testing.assert_allclose(calculate_ahv_non_worker(wealths), expected_base * 1.05)
    assert calculate_ahv_non_worker(349_999.0) == pytest.approx(556.50)
    assert calculate_ahv_non_worker(8_950_000.0) == pytest.approx(27_825.00)

def test_capital_withdrawal_tax():
    amounts = np.array([0, 50_000, 200_000, 1_000_000])
    tax = calculate_capital_withdrawal_tax(amounts, cantonal_multiplier=1.0, municipal_multiplier=1.19)
    assert tax[0] == 0.0
    assert tax[1] > 0.0
    assert tax[2] > tax[1]
    assert tax[3] > tax[2]

def test_negative_tax_inputs():
    # Negative incomes/wealth must not produce negative taxes (and AHV clamps at 556.50 CHF minimum incl. 5% admin fee)
    tax_inc = calculate_income_tax(np.array([-50_000, -100]))
    assert np.all(tax_inc == 0.0)
    tax_wealth = calculate_wealth_tax(np.array([-1_000_000, -50]))
    assert np.all(tax_wealth == 0.0)
    tax_cap = calculate_capital_withdrawal_tax(np.array([-200_000]))
    assert np.all(tax_cap == 0.0)
    tax_ahv = calculate_ahv_non_worker(np.array([-500_000, 0.0]), np.array([-10_000, 0.0]))
    assert np.all(tax_ahv == 556.5)
    # 2D array shape preservation across all four functions
    mat = np.array([[50_000.0, 200_000.0], [500_000.0, 1_000_000.0]])
    for fn in (calculate_income_tax, calculate_wealth_tax, calculate_capital_withdrawal_tax, calculate_ahv_non_worker):
        assert fn(mat).shape == (2, 2)

def test_ahv_scalar_vs_array():
    import pytest
    scalar_res = calculate_ahv_non_worker(500_000.0)
    assert isinstance(scalar_res, float)
    assert scalar_res == pytest.approx(954.0 * 1.05)
    
    arr_res = calculate_ahv_non_worker(np.array([500_000.0]))
    assert isinstance(arr_res, np.ndarray)
    assert arr_res.shape == (1,)
    assert arr_res[0] == pytest.approx(954.0 * 1.05)

def test_tax_functions_scalar_return():
    inc_tax = calculate_income_tax(80_000.0)
    assert isinstance(inc_tax, float)
    assert inc_tax > 0.0

    wealth_tax = calculate_wealth_tax(1_000_000.0)
    assert isinstance(wealth_tax, float)
    assert wealth_tax > 0.0

    cap_tax = calculate_capital_withdrawal_tax(200_000.0)
    assert isinstance(cap_tax, float)
    assert cap_tax > 0.0

def test_ahv_mixed_scalar_array():
    import pytest
    # Wealth is scalar, imputed pension is array
    res = calculate_ahv_non_worker(0.0, np.array([20_000.0, 50_000.0]))
    assert isinstance(res, np.ndarray)
    assert res.shape == (2,)
    assert res[0] < res[1]
    assert res[0] == pytest.approx(742.0 * 1.05)
    assert res[1] == pytest.approx(2014.0 * 1.05)


def test_ahv_step_boundary_exact_under_float64_scaling():
    # Verify `(350_000 * f) / f` never drops from 636*1.05*f to 530*1.05*f due to 1-ULP float64 division rounding.
    factors = np.linspace(1.01, 3.0, 500)
    scaled_wealth = 350_000.0 * factors
    indexed = factors * calculate_ahv_non_worker(scaled_wealth / factors)
    assert np.allclose(indexed, 636.0 * 1.05 * factors)


def test_zurich_capital_withdrawal_minimum_simple_tax_of_2pct():
    # § 37 StG ZH: rate of a pension of C/20. For C = 100k that pension is 5k, which
    # falls in the 0% bracket, so the 2% minimum simple state tax binds.
    # Federal (Art. 38 DBG): 1/5 of the Art. 36 tariff on the full 100k.
    from src.tax_engine import _federal_income_tariff
    expected = _federal_income_tariff(100_000.0) / 5.0 + 0.02 * 100_000 * (0.95 + 1.19)
    assert np.isclose(calculate_capital_withdrawal_tax(100_000.0, 0.95, 1.19), expected)
    # ~4.8% all-in, matching the official ESTV calculator (CHF 4,817 for Zurich City 2026).
    assert 0.047 < expected / 100_000 < 0.049


def test_zurich_capital_withdrawal_rate_rule_above_minimum():
    # C = 1M -> notional pension 50k. Zurich 2026 base tariff on 50k:
    zh_tariff_50k = 5_000 * 0.02 + 4_800 * 0.03 + 8_000 * 0.04 + 9_700 * 0.05 + 11_200 * 0.06 + 4_300 * 0.07
    rate = zh_tariff_50k / 50_000  # 4.04% > 2% minimum
    simple_tax = rate * 1_000_000
    # Federal tariff at 1M exceeds the 11.5% ceiling, so it is 11.5% / 5.
    fed = 0.115 * 1_000_000 / 5.0
    expected = fed + simple_tax * 2.14
    assert np.isclose(calculate_capital_withdrawal_tax(1_000_000.0, 0.95, 1.19), expected)


def test_capital_withdrawal_tax_is_progressive_in_effective_rate():
    amounts = np.array([50_000.0, 200_000.0, 500_000.0, 1_000_000.0, 3_000_000.0])
    eff = calculate_capital_withdrawal_tax(amounts) / amounts
    assert np.all(np.diff(eff) >= 0)


def test_federal_income_tax_capped_at_11_5_pct():
    # With zero cantonal/municipal multipliers only the federal tax remains.
    assert np.isclose(calculate_income_tax(2_000_000.0, 0.0, 0.0), 0.115 * 2_000_000)
    # Below the crossover the ordinary marginal tariff applies (average < 11.5%).
    assert calculate_income_tax(300_000.0, 0.0, 0.0) < 0.115 * 300_000
    # The cap is continuous: no jump at the crossover.
    x = np.linspace(700_000, 900_000, 2001)
    tax = calculate_income_tax(x, 0.0, 0.0)
    assert np.all(np.diff(tax) >= 0)
    assert np.max(np.diff(tax)) <= 0.132 * (x[1] - x[0]) + 1e-9


def test_capital_withdrawal_tax_homogeneous_under_bracket_scaling(monkeypatch):
    # The engine indexes brackets via T_indexed(x, f) == f * T(x / f). This must stay
    # exact for the § 37 rate rule, the 2% minimum, and the federal 11.5% cap.
    import src.tax_engine as te
    f = 1.37
    amounts = np.array([30_000.0, 150_000.0, 700_000.0, 5_000_000.0])
    via_identity = f * calculate_capital_withdrawal_tax(amounts / f)
    monkeypatch.setattr(te, "FEDERAL_INCOME_BRACKETS", [(t * f, r) for t, r in te.FEDERAL_INCOME_BRACKETS])
    monkeypatch.setattr(te, "ZURICH_INCOME_BRACKETS", [(t * f, r) for t, r in te.ZURICH_INCOME_BRACKETS])
    with_scaled_brackets = te.calculate_capital_withdrawal_tax(amounts)
    assert np.allclose(via_identity, with_scaled_brackets)


def test_default_multipliers_are_zurich_city_2026():
    from src.tax_engine import ZURICH_CANTONAL_MULTIPLIER, ZURICH_CITY_MUNICIPAL_MULTIPLIER
    assert (ZURICH_CANTONAL_MULTIPLIER, ZURICH_CITY_MUNICIPAL_MULTIPLIER) == (0.95, 1.19)
    for fn, x in ((calculate_income_tax, 90_000.0), (calculate_wealth_tax, 2_000_000.0),
                  (calculate_capital_withdrawal_tax, 400_000.0)):
        assert fn(x) == fn(x, 0.95, 1.19)


# Reference values from the official ESTV tax calculator
# (swisstaxcalculator.estv.admin.ch, API_calculateSimpleTaxes /
# API_calculateManyCapitalTaxes), tax year 2026, Zurich City (BFS 261), single,
# no children, no church tax, queried 2026-09-24. Each tuple is
# (amount, federal, cantonal, municipal) in CHF. The calculator floors taxable
# amounts to CHF 100 (income) / CHF 1,000 (wealth) and rounds taxes to whole CHF;
# the model does not, hence the small absolute tolerance. The CHF 24 Zurich
# personal tax (Personalsteuer) is excluded because it is not modelled.
ESTV_2026_INCOME = [
    (30_000, 114, 783, 981),
    (60_000, 671, 2_597, 3_253),
    (100_000, 2_684, 5_862, 7_342),
    (150_000, 7_076, 10_569, 13_239),
    (250_000, 19_503, 21_518, 26_955),
    (500_000, 52_503, 52_235, 65_431),
    (1_000_000, 115_000, 113_985, 142_781),
]
ESTV_2026_WEALTH = [
    (500_000, 0, 284, 355),
    (1_000_000, 0, 889, 1_113),
    (2_000_000, 0, 2_613, 3_273),
    (3_000_000, 0, 4_826, 6_046),
    (4_000_000, 0, 7_532, 9_435),
]
ESTV_2026_CAPITAL = [
    (20_000, 7, 380, 476),
    (50_000, 80, 950, 1_190),
    (100_000, 537, 1_900, 2_380),
    (250_000, 3_901, 4_750, 5_950),
    (500_000, 10_501, 10_906, 13_661),
    (750_000, 17_101, 23_351, 29_250),
    (1_000_000, 23_000, 38_418, 48_124),
    (2_000_000, 46_000, 117_230, 146_846),
    (5_000_000, 115_000, 430_369, 539_094),
]


def test_income_tax_matches_estv_2026():
    import pytest
    from src.tax_engine import _federal_income_tariff
    for amount, fed, canton, city in ESTV_2026_INCOME:
        assert _federal_income_tariff(float(amount)) == pytest.approx(fed, abs=2)
        assert calculate_income_tax(float(amount)) == pytest.approx(fed + canton + city, abs=4)


def test_wealth_tax_matches_estv_2026():
    import pytest
    for amount, _, canton, city in ESTV_2026_WEALTH:
        assert calculate_wealth_tax(float(amount), 0.95, 0.0) == pytest.approx(canton, abs=0.55)
        assert calculate_wealth_tax(float(amount), 0.0, 1.19) == pytest.approx(city, abs=0.55)
        assert calculate_wealth_tax(float(amount)) == pytest.approx(canton + city, abs=1.05)


def test_capital_withdrawal_tax_matches_estv_2026():
    import pytest
    for amount, fed, canton, city in ESTV_2026_CAPITAL:
        assert calculate_capital_withdrawal_tax(float(amount)) == pytest.approx(fed + canton + city, abs=3)




def test_foreign_tax_credit_is_the_smaller_of_withholding_and_swiss_tax_on_the_income():
    import pytest
    from src.tax_engine import calculate_foreign_tax_credit

    # Average Swiss rate 12% on 10,000 of foreign income: maximum 1,200 < 1,500 withheld.
    assert calculate_foreign_tax_credit(1_500.0, 10_000.0, 12_000.0, 100_000.0) == pytest.approx(1_200.0)
    # Average rate 20%: the 1,500 withheld is credited in full.
    assert calculate_foreign_tax_credit(1_500.0, 10_000.0, 20_000.0, 100_000.0) == pytest.approx(1_500.0)
    # No Swiss tax (e.g. income below the tariff threshold): nothing to credit.
    assert calculate_foreign_tax_credit(1_500.0, 10_000.0, 0.0, 10_000.0) == 0.0
    assert calculate_foreign_tax_credit(1_500.0, 10_000.0, 0.0, 0.0) == 0.0
    out = calculate_foreign_tax_credit(np.array([1_500.0, 300.0]), np.array([10_000.0, 2_000.0]), 12_000.0, 100_000.0)
    np.testing.assert_allclose(out, [1_200.0, 240.0])
    # Foreign income above the taxable income (large AHV deduction): the credit is capped at the
    # whole Swiss income tax and never makes it negative.
    assert calculate_foreign_tax_credit(7_500.0, 50_000.0, 1_300.0, 26_000.0) == pytest.approx(1_300.0)


def test_calculate_bracket_tax_matches_reference_across_shapes_and_edge_cases():
    import pytest
    from src.tax_engine import FEDERAL_INCOME_BRACKETS, ZURICH_INCOME_BRACKETS, _calculate_bracket_tax

    def _ref(x, brackets):
        arr = np.maximum(0.0, np.asarray(x, dtype=float))
        tax = np.zeros_like(arr, dtype=float)
        for i, (t, r) in enumerate(brackets):
            hi = brackets[i + 1][0] if i + 1 < len(brackets) else np.inf
            tax += np.clip(arr - t, 0.0, hi - t) * r
        return tax

    sample_1d = np.array([-5_000.0, 0.0, 15_200.0, 33_200.0, 120_000.0, 793_300.0, 2_000_000.0])
    for brackets in (FEDERAL_INCOME_BRACKETS, ZURICH_INCOME_BRACKETS, [(0.0, 0.0), (100.0, 0.10), (500.0, 0.25)]):
        np.testing.assert_allclose(_calculate_bracket_tax(sample_1d, brackets), _ref(sample_1d, brackets), rtol=1e-13, atol=1e-12)

    # 0-D scalar, 2-D array, empty array, and empty bracket list.
    assert _calculate_bracket_tax(np.array(120_000.0), FEDERAL_INCOME_BRACKETS).shape == ()
    assert float(_calculate_bracket_tax(np.array(120_000.0), FEDERAL_INCOME_BRACKETS)) == pytest.approx(
        float(_ref(120_000.0, FEDERAL_INCOME_BRACKETS))
    )
    grid_2d = sample_1d.reshape(1, -1)
    out_2d = _calculate_bracket_tax(grid_2d, ZURICH_INCOME_BRACKETS)
    assert out_2d.shape == grid_2d.shape
    np.testing.assert_allclose(out_2d, _ref(grid_2d, ZURICH_INCOME_BRACKETS), rtol=1e-13, atol=1e-12)
    assert _calculate_bracket_tax(np.array([]), FEDERAL_INCOME_BRACKETS).shape == (0,)
    np.testing.assert_array_equal(_calculate_bracket_tax(sample_1d, []), np.zeros_like(sample_1d))

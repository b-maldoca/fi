"""Unit tests for Swiss Federal & Canton Zurich tax and AHV calculations."""

import numpy as np
import pytest

import src.tax_engine as te
from src.tax_engine import (
    FEDERAL_INCOME_BRACKETS,
    ZURICH_CANTONAL_MULTIPLIER,
    ZURICH_CITY_MUNICIPAL_MULTIPLIER,
    ZURICH_INCOME_BRACKETS,
    _calculate_bracket_tax,
    _federal_income_tariff,
    ahv_claiming_factor,
    calculate_ahv_non_worker,
    calculate_capital_withdrawal_tax,
    calculate_foreign_tax_credit,
    calculate_income_tax,
    calculate_wealth_tax,
)


def test_wealth_tax_threshold():
    wealth = np.array([0, 81_000, 81_001, 1_000_000])
    tax = calculate_wealth_tax(wealth, cantonal_multiplier=1.0, municipal_multiplier=1.19)
    assert tax[0] == 0.0
    assert tax[1] == 0.0  # Exactly at 2026 § 47 Abs. 1 StG ZH 81k threshold (tax-free)
    assert tax[2] > 0.0
    assert tax[3] > tax[2]


def test_ahv_precise():
    # 2027 Art. 28 Abs. 1 AHVV (AS 2026 541) / Merkblatt 2.03 table (base and +5% SVA Zürich admin fee).
    wealths = np.array([
        359_999, 360_000, 410_000, 510_000, 1_010_000,
        1_760_000, 1_810_000, 2_010_000, 3_010_000, 9_110_000, 9_160_000, 9_500_000,
    ])
    expected_base = np.array([
        541.0, 657.2, 763.2, 975.2, 2_035.2,
        3_625.2, 3_784.2, 4_420.2, 7_600.2, 26_998.2, 27_050.0, 27_050.0,
    ])
    np.testing.assert_allclose(calculate_ahv_non_worker(wealths, admin_fee_rate=0.0), expected_base)
    np.testing.assert_allclose(calculate_ahv_non_worker(wealths), expected_base * 1.05)
    assert calculate_ahv_non_worker(359_999.0) == pytest.approx(568.05)
    assert calculate_ahv_non_worker(9_160_000.0) == pytest.approx(28_402.50)


def test_ahv_claiming_factor_schedule_and_validation():
    expected = {63: 0.864, 64: 0.932, 65: 1.0, 66: 1.052, 67: 1.108, 68: 1.171, 69: 1.240, 70: 1.315}
    for age, factor in expected.items():
        assert ahv_claiming_factor(age) == pytest.approx(factor)
    for bad in (62, 71, True, 65.0):
        with pytest.raises(ValueError, match="ahv_claiming_age"):
            ahv_claiming_factor(bad)


def test_negative_tax_inputs_and_2d_shape():
    assert np.all(calculate_income_tax(np.array([-50_000, -100])) == 0.0)
    assert np.all(calculate_wealth_tax(np.array([-1_000_000, -50])) == 0.0)
    assert np.all(calculate_capital_withdrawal_tax(np.array([-200_000])) == 0.0)
    assert np.all(calculate_ahv_non_worker(np.array([-500_000, 0.0]), np.array([-10_000, 0.0])) == pytest.approx(568.05))

    mat = np.array([[50_000.0, 200_000.0], [500_000.0, 1_000_000.0]])
    for fn in (calculate_income_tax, calculate_wealth_tax, calculate_capital_withdrawal_tax, calculate_ahv_non_worker):
        assert fn(mat).shape == (2, 2)


def test_scalar_and_array_return_types():
    for fn, val in (
        (calculate_income_tax, 80_000.0),
        (calculate_wealth_tax, 1_000_000.0),
        (calculate_capital_withdrawal_tax, 200_000.0),
        (calculate_ahv_non_worker, 500_000.0),
    ):
        scalar_res = fn(val)
        arr_res = fn(np.array([val]))
        assert isinstance(scalar_res, float) and scalar_res > 0.0
        assert isinstance(arr_res, np.ndarray) and arr_res.shape == (1,)
        assert arr_res[0] == pytest.approx(scalar_res)


def test_ahv_mixed_scalar_array():
    # 20x 20_500 = 410_000 -> 763.20; 20x 50_500 = 1_010_000 -> 2_035.20.
    res = calculate_ahv_non_worker(0.0, np.array([20_500.0, 50_500.0]))
    assert isinstance(res, np.ndarray) and res.shape == (2,)
    np.testing.assert_allclose(res, [763.20 * 1.05, 2_035.20 * 1.05])


def test_ahv_step_boundary_exact_under_float64_scaling():
    # `(360_000 * f) / f` must never drop from 657.20*1.05*f to 541*1.05*f due to 1-ULP division rounding.
    factors = np.linspace(1.01, 3.0, 500)
    indexed = factors * calculate_ahv_non_worker((360_000.0 * factors) / factors)
    np.testing.assert_allclose(indexed, 657.20 * 1.05 * factors)


def test_zurich_capital_withdrawal_minimum_simple_tax_of_2pct():
    # § 37 StG ZH: rate of a pension of C/20 (5k -> 0% bracket -> 2% minimum simple state tax).
    expected = _federal_income_tariff(100_000.0) / 5.0 + 0.02 * 100_000 * (0.95 + 1.19)
    assert calculate_capital_withdrawal_tax(100_000.0, 0.95, 1.19) == pytest.approx(expected)
    assert 0.047 < expected / 100_000 < 0.049


def test_zurich_capital_withdrawal_rate_rule_above_minimum():
    zh_tariff_50k = 5_000 * 0.02 + 4_800 * 0.03 + 8_000 * 0.04 + 9_700 * 0.05 + 11_200 * 0.06 + 4_300 * 0.07
    simple_tax = (zh_tariff_50k / 50_000) * 1_000_000
    expected = (0.115 * 1_000_000 / 5.0) + simple_tax * 2.14
    assert calculate_capital_withdrawal_tax(1_000_000.0, 0.95, 1.19) == pytest.approx(expected)


def test_capital_withdrawal_tax_is_progressive_in_effective_rate():
    amounts = np.array([50_000.0, 200_000.0, 500_000.0, 1_000_000.0, 3_000_000.0])
    eff = calculate_capital_withdrawal_tax(amounts) / amounts
    assert np.all(np.diff(eff) >= 0)


def test_federal_income_tax_capped_at_11_5_pct():
    assert calculate_income_tax(2_000_000.0, 0.0, 0.0) == pytest.approx(0.115 * 2_000_000)
    assert calculate_income_tax(300_000.0, 0.0, 0.0) < 0.115 * 300_000
    x = np.linspace(700_000, 900_000, 2001)
    tax = calculate_income_tax(x, 0.0, 0.0)
    assert np.all(np.diff(tax) >= 0)
    assert np.max(np.diff(tax)) <= 0.132 * (x[1] - x[0]) + 1e-9


def test_capital_withdrawal_tax_homogeneous_under_bracket_scaling(monkeypatch):
    f = 1.37
    amounts = np.array([30_000.0, 150_000.0, 700_000.0, 5_000_000.0])
    via_identity = f * calculate_capital_withdrawal_tax(amounts / f)
    monkeypatch.setattr(te, "FEDERAL_INCOME_BRACKETS", [(t * f, r) for t, r in te.FEDERAL_INCOME_BRACKETS])
    monkeypatch.setattr(te, "ZURICH_INCOME_BRACKETS", [(t * f, r) for t, r in te.ZURICH_INCOME_BRACKETS])
    np.testing.assert_allclose(via_identity, te.calculate_capital_withdrawal_tax(amounts))


def test_default_multipliers_are_zurich_city_2026():
    assert (ZURICH_CANTONAL_MULTIPLIER, ZURICH_CITY_MUNICIPAL_MULTIPLIER) == (0.95, 1.19)
    for fn, x in (
        (calculate_income_tax, 90_000.0),
        (calculate_wealth_tax, 2_000_000.0),
        (calculate_capital_withdrawal_tax, 400_000.0),
    ):
        assert fn(x) == fn(x, 0.95, 1.19)


# Reference values from the official ESTV tax calculator
# (swisstaxcalculator.estv.admin.ch, API_calculateSimpleTaxes /
# API_calculateManyCapitalTaxes), tax year 2026, Zurich City (BFS 261), single,
# no children, no church tax, queried 2026-09-24. Each tuple is
# (amount, federal, cantonal, municipal) in CHF.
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


@pytest.mark.parametrize("amount, fed, canton, city", ESTV_2026_INCOME)
def test_income_tax_matches_estv_2026(amount, fed, canton, city):
    assert _federal_income_tariff(float(amount)) == pytest.approx(fed, abs=2)
    assert calculate_income_tax(float(amount)) == pytest.approx(fed + canton + city, abs=4)


@pytest.mark.parametrize("amount, _, canton, city", ESTV_2026_WEALTH)
def test_wealth_tax_matches_estv_2026(amount, _, canton, city):
    assert calculate_wealth_tax(float(amount), 0.95, 0.0) == pytest.approx(canton, abs=0.55)
    assert calculate_wealth_tax(float(amount), 0.0, 1.19) == pytest.approx(city, abs=0.55)
    assert calculate_wealth_tax(float(amount)) == pytest.approx(canton + city, abs=1.05)


@pytest.mark.parametrize("amount, fed, canton, city", ESTV_2026_CAPITAL)
def test_capital_withdrawal_tax_matches_estv_2026(amount, fed, canton, city):
    assert calculate_capital_withdrawal_tax(float(amount)) == pytest.approx(fed + canton + city, abs=3)


def test_foreign_tax_credit_is_the_smaller_of_withholding_and_swiss_tax_on_the_income():
    assert calculate_foreign_tax_credit(1_500.0, 10_000.0, 12_000.0, 100_000.0) == pytest.approx(1_200.0)
    assert calculate_foreign_tax_credit(1_500.0, 10_000.0, 20_000.0, 100_000.0) == pytest.approx(1_500.0)
    assert calculate_foreign_tax_credit(1_500.0, 10_000.0, 0.0, 10_000.0) == 0.0
    assert calculate_foreign_tax_credit(1_500.0, 10_000.0, 0.0, 0.0) == 0.0
    out = calculate_foreign_tax_credit(np.array([1_500.0, 300.0]), np.array([10_000.0, 2_000.0]), 12_000.0, 100_000.0)
    np.testing.assert_allclose(out, [1_200.0, 240.0])
    # Foreign income above taxable income (large AHV deduction): capped at whole Swiss tax.
    assert calculate_foreign_tax_credit(7_500.0, 50_000.0, 1_300.0, 26_000.0) == pytest.approx(1_300.0)


def test_calculate_bracket_tax_matches_reference_across_shapes_and_edge_cases():
    def _ref(x, brackets):
        arr = np.maximum(0.0, np.asarray(x, dtype=float))
        tax = np.zeros_like(arr, dtype=float)
        for i, (t, r) in enumerate(brackets):
            hi = brackets[i + 1][0] if i + 1 < len(brackets) else np.inf
            tax += np.clip(arr - t, 0.0, hi - t) * r
        return tax

    sample_1d = np.array([-5_000.0, 0.0, 15_200.0, 33_200.0, 120_000.0, 793_300.0, 2_000_000.0])
    for brackets in (FEDERAL_INCOME_BRACKETS, ZURICH_INCOME_BRACKETS, [(0.0, 0.0), (100.0, 0.10), (500.0, 0.25)]):
        np.testing.assert_allclose(
            _calculate_bracket_tax(sample_1d, brackets), _ref(sample_1d, brackets), rtol=1e-13, atol=1e-12
        )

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

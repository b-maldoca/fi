"""Data sanity, CSV provenance pins, package exports, build sync, and cohort-alignment tests."""

import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

import src
from src import historic_returns as chf
from src import historic_returns_eur as eur

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO_ROOT, "data")


@pytest.mark.parametrize(
    "filename",
    [
        "us_stocks.csv",
        "ex_us_stocks.csv",
        "usd_chf.csv",
        "ch_inflation.csv",
        "us_cpi.csv",
        "gold_usd.csv",
        "usd_eur.csv",
        "at_inflation.csv",
    ],
)
def test_monthly_csvs_are_monotone_positive_and_duplicate_free(filename):
    df = pd.read_csv(os.path.join(DATA, filename), header=None, names=["m", "y", "v"])
    assert not df.empty
    assert df["m"].between(1, 12).all()
    assert np.isfinite(df["v"]).all() and (df["v"] > 0).all()
    periods = pd.PeriodIndex(pd.to_datetime(dict(year=df.y, month=df.m, day=1)), freq="M")
    assert periods.is_monotonic_increasing
    assert not periods.has_duplicates


def test_ch_inflation_csv_is_gap_free_and_matches_official_2022_2025_fso():
    df = pd.read_csv(os.path.join(DATA, "ch_inflation.csv"), header=None, names=["m", "y", "v"])
    s = pd.Series(df.v.values, index=pd.PeriodIndex(pd.to_datetime(dict(year=df.y, month=df.m, day=1)), freq="M"))
    full = pd.period_range("1921-01", "2025-12", freq="M")
    assert s.reindex(full).notna().all(), "missing month in data/ch_inflation.csv"
    # Post-1950 Swiss CPI never jumps by >2.5% in a single month (guards against corrupt rows like old Sep 2022 +2.96%).
    mom_post_1950 = s[s.index.year >= 1950].pct_change().dropna()
    assert mom_post_1950.abs().max() < 0.025
    # Official FSO/SNB Dec/Dec inflation rates for 2022-2025.
    dec = s[s.index.month == 12]
    dec_yoy = {p.year: float(dec[p] / dec[p - 12] - 1.0) for p in dec.index if p.year in (2022, 2023, 2024, 2025)}
    assert dec_yoy[2022] == pytest.approx(0.0284, abs=0.001)
    assert dec_yoy[2023] == pytest.approx(0.0172, abs=0.001)
    assert dec_yoy[2024] == pytest.approx(0.0063, abs=0.001)
    assert dec_yoy[2025] == pytest.approx(0.0006, abs=0.001)


def test_jst_exus_csv_has_real_gdp_coverage_and_no_currency_reform_spikes():
    df = pd.read_csv(os.path.join(DATA, "jst_exus_usd.csv")).set_index("year")
    assert list(df.index) == list(range(1900, 1970))
    sub = df.loc[1922:1969]
    assert np.isfinite(sub["tr_usd"]).all()
    assert (sub["n_countries"] >= 13).all()
    # Guards against both raw German currency-reform spikes (+152% in 1923) and the old Belgium+Spain 1940 spike (+51.7%).
    assert sub["tr_usd"].max() < 0.60
    assert sub["tr_usd"].min() > -0.45
    assert sub.loc[1940, "tr_usd"] < 0.25


@pytest.mark.parametrize(
    "mod, suffix, infl_attr, ppp_kw",
    [
        (chf, "CHF", "HISTORIC_SWISS_INFLATION", "real_chf_appreciation"),
        (eur, "EUR", "HISTORIC_AUSTRIAN_INFLATION", "real_eur_appreciation"),
    ],
)
def test_historic_backtesting_cohorts_align_with_calendar_slices(mod, suffix, infl_attr, ppp_kw):
    """Run i must replay the exact monthly return and annual inflation slice starting at HISTORIC_YEARS[i]."""
    duration = 30
    total_years = len(mod.HISTORIC_YEARS)
    n_cohorts = total_years - duration + 1
    ret = mod.get_historic_return_matrix(duration, seed=42)
    inf = mod.get_historic_inflation_matrix(duration)
    assert ret.shape == (n_cohorts, duration * 12, mod.NUM_ASSETS)
    assert inf.shape == (n_cohorts, duration)

    series = [
        getattr(mod, f"MONTHLY_US_{suffix}"),
        getattr(mod, f"MONTHLY_NON_US_{suffix}"),
        getattr(mod, f"MONTHLY_CASH_{suffix}"),
        getattr(mod, f"MONTHLY_GOLD_{suffix}"),
    ]
    infl = getattr(mod, infl_attr)
    for i in (0, 1, n_cohorts // 2, n_cohorts - 1):
        a, b = i * 12, (i + duration) * 12
        for col, arr in enumerate(series):
            np.testing.assert_array_equal(ret[i, :, col], arr[a:b])
        np.testing.assert_array_equal(inf[i, :], infl[i : i + duration])

    # Also verify alignment under the app default PPP=0.0: foreign columns scale uniformly, cash is unchanged.
    ret_ppp0 = mod.get_historic_return_matrix(duration, seed=42, **{ppp_kw: 0.0})
    hist_ppp = getattr(mod, f"HISTORIC_REAL_{suffix}_APPRECIATION")
    month_adj = (1.0 / (1.0 - hist_ppp)) ** (1.0 / 12.0)
    for i in (0, 1, n_cohorts - 1):
        a, b = i * 12, (i + duration) * 12
        for col in mod.FOREIGN_ASSET_COLS:
            np.testing.assert_allclose(ret_ppp0[i, :, col], (1.0 + series[col][a:b]) * month_adj - 1.0, rtol=1e-12)
        np.testing.assert_array_equal(ret_ppp0[i, :, 2], series[2][a:b])


def test_historic_real_chf_appreciation_is_derived_from_data():
    def dec(name):
        df = pd.read_csv(os.path.join(DATA, name), header=None, names=["m", "y", "v"])
        return df[df.m == 12].set_index("y").v

    fx, ch, us = dec("usd_chf.csv"), dec("ch_inflation.csv"), dec("us_cpi.csv")
    y0, y1 = int(chf.HISTORIC_YEARS[0]) - 1, int(chf.HISTORIC_YEARS[-1])
    n = y1 - y0
    fx_drift = (fx[y1] / fx[y0]) ** (1 / n)
    ppp_drift = ((ch[y1] / ch[y0]) / (us[y1] / us[y0])) ** (1 / n)
    expected = 1.0 - fx_drift / ppp_drift
    assert abs(chf.HISTORIC_REAL_CHF_APPRECIATION - expected) < 5e-5
    assert 0.006 < chf.HISTORIC_REAL_CHF_APPRECIATION < 0.008


def test_cash_series_is_retail_savings_rate():
    """retail_rate = SNB savings deposits from 1933 (never negative, no money-market spikes)."""
    cash = pd.read_csv(os.path.join(DATA, "ch_cash_rate.csv")).set_index("year")
    assert (cash.retail_rate >= 0).all()
    assert (cash.loc[:1932, "retail_rate"] == cash.loc[:1932, "wholesale_rate"]).all()
    assert cash.loc[1989, "wholesale_rate"] > 0.09
    assert 0.03 < cash.loc[1989, "retail_rate"] < 0.04
    assert (cash.loc[2015:2022, "wholesale_rate"] < 0).all()
    assert (cash.loc[2015:2022, "retail_rate"] > 0).all()
    i1989 = int(np.where(chf.HISTORIC_YEARS == 1989)[0][0])
    assert abs(chf.HISTORIC_RETURNS_CASH_CHF[i1989] - cash.loc[1989, "retail_rate"]) < 1e-3


def test_us_cpi_uses_bls_cpiaucns_from_1913():
    cpi = pd.read_csv(os.path.join(DATA, "us_cpi.csv"), header=None, names=["m", "y", "v"])
    v = cpi.set_index(["y", "m"]).v
    assert v[(1913, 1)] == 9.8
    assert v[(2025, 12)] > 300
    assert cpi.y.min() == 1871
    assert not cpi.duplicated(["y", "m"]).any()


def test_package_exports_resolve_and_have_no_duplicates():
    assert src.__all__
    assert len(src.__all__) == len(set(src.__all__))
    for sym in src.__all__:
        assert hasattr(src, sym), sym
    for required in ("SimConfig", "run_simulation", "estimate_year_0_taxes", "find_highest_safe_spending", "get_jurisdiction"):
        assert required in src.__all__


def test_generated_historic_returns_in_sync():
    script_path = os.path.join(REPO_ROOT, "scripts", "build_historic_returns.py")

    # Importing the build script must have no side effect (main() guard).
    spec = importlib.util.spec_from_file_location("_build_historic_returns_check", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.build)

    # Rebuilding via `--output` must reproduce both committed modules byte-for-byte.
    for currency, module in (("CHF", "historic_returns.py"), ("EUR", "historic_returns_eur.py")):
        with open(os.path.join(REPO_ROOT, "src", module), encoding="utf-8") as f:
            committed = f.read()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, module)
            subprocess.run(
                [sys.executable, script_path, "--currency", currency, "--output", out_file],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            with open(out_file, encoding="utf-8") as f:
                fresh = f.read()
        assert fresh == committed, f"src/{module} is out of sync with scripts/build_historic_returns.py"

"""Build src/historic_returns.py (CHF) or src/historic_returns_eur.py (EUR) from data/.

Offline. Run `scripts/fetch_source_data.py` first if the sources need refreshing (and
`scripts/fetch_source_data_at.py` for the EUR build).

    python scripts/build_historic_returns.py                  # CHF -> src/historic_returns.py
    python scripts/build_historic_returns.py --currency EUR   # EUR -> src/historic_returns_eur.py

EUR build (Austria, PRD §6.4.F): the USD index levels are converted at month-end EUR/USD and
deflated with Austrian CPI. SWISS DATA STANDS IN where no usable Austrian data exists:
  1922-1957 : inflation = Swiss CPI (chained onto Austrian CPI at Dec 1957), EUR Cash = Swiss
              savings rate, EUR/USD = relative-PPP-implied rate (Swiss vs US CPI), not a market rate.
  1958-1999 : EUR Cash = Swiss savings rate translated to EUR under relative PPP
              (1 + r_CH) * (1 + pi_AT) / (1 + pi_CH) - 1.
  2000+     : EUR Cash = ECB MIR rate on Austrian household deposits with agreed maturity <= 1 year.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.path.join(BASE, 'data')

# Swiss CPI (our inflation deflator) starts in 1921, so the first full calendar
# year of returns is 1922. JST ex-US starts in 1900, US equities in 1871.
START_YEAR = 1922
GOLD_REAL_FROM = 1968      # LBMA London fix; before this the legacy price series, smoothed per year
EXUS_REAL_FROM = 1970      # MSCI EAFE inception; before this we use JST
# EUR build only: last year whose inflation, cash and EUR/USD are Swiss-data stand-ins, and
# last year whose EUR Cash return is the PPP-translated Swiss savings rate.
SWISS_PROXY_LAST_YEAR = 1957
CASH_SWISS_PROXY_LAST_YEAR = 1999
DEC = 8


def load_monthly(filename: str) -> pd.Series:
    df = pd.read_csv(os.path.join(DATA, filename), header=None, names=['m', 'y', 'v'])
    df['v'] = pd.to_numeric(df.v, errors='coerce')
    df = df.dropna()
    df['ym'] = pd.PeriodIndex(pd.to_datetime(dict(year=df.y, month=df.m, day=1)), freq='M')
    return df.drop_duplicates('ym').set_index('ym').v.sort_index()


def dec_value(series: pd.Series, year: int) -> float:
    return series[pd.Period(f'{year}-12', 'M')]


def smooth(annual_return: float) -> float:
    """Expand one annual return into 12 equal geometric monthly returns."""
    return (1.0 + max(annual_return, -0.999999)) ** (1.0 / 12.0) - 1.0


def fmt(arr, per_line: int = 8, dec: int | None = None) -> str:
    dec = DEC if dec is None else dec
    out, cells = [], [f'{x:.{dec}f}' for x in arr]
    for i in range(0, len(cells), per_line):
        out.append('    ' + ', '.join(cells[i:i + per_line]) + ',')
    return '\n'.join(out)


def fmt_bool(d: dict[int, bool], years: np.ndarray) -> str:
    cells = ['True' if d[y] else 'False' for y in years]
    return '\n'.join('    ' + ', '.join(cells[i:i + 12]) + ','
                     for i in range(0, len(cells), 12))


def build(currency: str = 'CHF', output: str | None = None) -> str:
    ccy = currency
    src_file = output or os.path.join(BASE, 'src', 'historic_returns.py' if ccy == 'CHF' else 'historic_returns_eur.py')
    print(f'Building {ccy} from {DATA}')

    us_idx = load_monthly('us_stocks.csv')
    exus_idx = load_monthly('ex_us_stocks.csv')
    fx = load_monthly('usd_chf.csv')
    cpi = load_monthly('ch_inflation.csv')
    us_cpi = load_monthly('us_cpi.csv')
    gold_usd = load_monthly('gold_usd.csv')
    jst = pd.read_csv(os.path.join(DATA, 'jst_exus_usd.csv'))
    ch_cash_df = pd.read_csv(os.path.join(DATA, 'ch_cash_rate.csv')).set_index('year')

    if ccy == 'CHF':
        home_cash_rate = ch_cash_df['retail_rate']
    else:
        # ------------------------------------------------- EUR (Austria) composites
        ch_cpi = cpi
        at_fx = load_monthly('usd_eur.csv')          # EUR per USD, month-end, 1957+
        at_cpi = load_monthly('at_inflation.csv')    # Austrian CPI, monthly, 1948+
        at_cash_df = pd.read_csv(os.path.join(DATA, 'at_cash_rate.csv')).set_index('year')
        anchor = pd.Period(f'{SWISS_PROXY_LAST_YEAR}-12', 'M')
        assert anchor in at_fx.index and anchor in at_cpi.index, 'need Dec 1957 EUR/USD and Austrian CPI'
        assert int(at_cash_df.index.min()) == CASH_SWISS_PROXY_LAST_YEAR + 1, 'Austrian cash data must start in 2000'

        # Inflation: Swiss CPI (1921-1957) chained onto the Austrian CPI at Dec 1957, so every
        # pre-1958 inflation rate IS the Swiss rate and every later one is Austrian.
        swiss_leg = ch_cpi[ch_cpi.index <= anchor] * (at_cpi[anchor] / ch_cpi[anchor])
        cpi = pd.concat([swiss_leg, at_cpi[at_cpi.index > anchor]]).sort_index()

        # EUR/USD before 1958: relative-PPP-implied from Swiss vs US CPI, anchored to the market
        # rate at Dec 1957 and interpolated geometrically between Decembers (no market rate exists
        # for a currency that did not exist; the Austrian schilling history is unusable pre-1957).
        ppp_dec = {y: at_fx[anchor]
                   * (dec_value(ch_cpi, y) / dec_value(ch_cpi, SWISS_PROXY_LAST_YEAR))
                   / (dec_value(us_cpi, y) / dec_value(us_cpi, SWISS_PROXY_LAST_YEAR))
                   for y in range(START_YEAR - 1, SWISS_PROXY_LAST_YEAR + 1)}
        synth_idx = [pd.Period(f'{START_YEAR - 1}-12', 'M')]
        synth_val = [ppp_dec[START_YEAR - 1]]
        for y in range(START_YEAR, SWISS_PROXY_LAST_YEAR + 1):
            for m in range(1, 13):
                synth_idx.append(pd.Period(f'{y}-{m:02d}', 'M'))
                synth_val.append(ppp_dec[y - 1] * (ppp_dec[y] / ppp_dec[y - 1]) ** (m / 12.0))
        fx = pd.concat([pd.Series(synth_val, index=pd.PeriodIndex(synth_idx)), at_fx[at_fx.index > anchor]]).sort_index()

        # EUR Cash (annual): Swiss savings rate as-is through 1957, PPP-translated Swiss savings
        # rate 1958-1999, ECB MIR Austrian household agreed-maturity (<= 1 year) rate from 2000.
        rates = {}
        for y in range(START_YEAR, int(at_cash_df.index.max()) + 1):
            if y > CASH_SWISS_PROXY_LAST_YEAR:
                rates[y] = float(at_cash_df.loc[y, 'retail_rate'])
            elif y <= SWISS_PROXY_LAST_YEAR:
                rates[y] = float(ch_cash_df.loc[y, 'retail_rate'])
            else:
                pi_home = dec_value(cpi, y) / dec_value(cpi, y - 1) - 1.0
                pi_ch = dec_value(ch_cpi, y) / dec_value(ch_cpi, y - 1) - 1.0
                rates[y] = (1.0 + float(ch_cash_df.loc[y, 'retail_rate'])) * (1.0 + pi_home) / (1.0 + pi_ch) - 1.0
        home_cash_rate = pd.Series(rates)
        print(f'EUR: inflation/cash/FX from Swiss data {START_YEAR}-{SWISS_PROXY_LAST_YEAR}; '
              f'PPP-translated Swiss cash to {CASH_SWISS_PROXY_LAST_YEAR}; Austrian data afterwards')

    # ---------------------------------------------------------------- calendar
    last_year = min(int(us_idx.index[-1].year), int(exus_idx.index[-1].year),
                    int(fx.index[-1].year), int(cpi.index[-1].year),
                    int(home_cash_rate.index.max()))
    while not all(pd.Period(f'{last_year}-12', 'M') in s.index for s in (us_idx, exus_idx, fx, cpi)):
        last_year -= 1
    years = np.arange(START_YEAR, last_year + 1)
    months = pd.period_range(f'{START_YEAR}-01', f'{last_year}-12', freq='M')
    print(f'Calendar: {years[0]}-{years[-1]}  ({len(years)} years, {len(months)} months)')

    def home_monthly_from_index(idx: pd.Series) -> pd.Series:
        return (idx * fx).pct_change(fill_method=None)

    # ------------------------------------------------- US equities (real monthly)
    us_monthly_all = home_monthly_from_index(us_idx)
    us_usd_monthly_all = us_idx.pct_change()
    monthly_us = us_monthly_all.reindex(months)
    assert monthly_us.notna().all(), 'gap in US monthly series'

    # ------------------------------------------------ ex-US equities (spliced)
    exus_real = home_monthly_from_index(exus_idx)
    fx_dec = fx[fx.index.month == 12]
    fx_dec.index = fx_dec.index.year
    jst = jst.set_index('year')

    monthly_exus = pd.Series(index=months, dtype=float)
    n_smoothed_exus = 0
    for y in years:
        sel = [p for p in months if p.year == y]
        if y >= EXUS_REAL_FROM:
            monthly_exus.loc[sel] = exus_real.reindex(sel).values
        else:
            tr_usd = float(jst.loc[y, 'tr_usd'])
            fx_chg = fx_dec[y] / fx_dec[y - 1] - 1.0
            monthly_exus.loc[sel] = smooth((1.0 + tr_usd) * (1.0 + fx_chg) - 1.0)
            n_smoothed_exus += 1
    assert monthly_exus.notna().all(), 'gap in ex-US monthly series'
    print(f'ex-US: {n_smoothed_exus} years from JST (annual, smoothed), '
          f'{len(years) - n_smoothed_exus} years real monthly')

    # ---------------------------------------------------------- gold (spliced)
    gold_real = home_monthly_from_index(gold_usd)
    monthly_gold = pd.Series(index=months, dtype=float)
    n_smoothed_gold = 0
    for y in years:
        sel = [p for p in months if p.year == y]
        if y >= GOLD_REAL_FROM:
            monthly_gold.loc[sel] = gold_real.reindex(sel).values
        else:
            g0, g1 = gold_usd.get(pd.Period(f'{y - 1}-12', 'M')), gold_usd.get(pd.Period(f'{y}-12', 'M'))
            assert g0 and g1, f'gap in gold USD series at Dec {y - 1} / Dec {y}'
            ann = (g1 / g0) * (fx_dec[y] / fx_dec[y - 1]) - 1.0
            monthly_gold.loc[sel] = smooth(ann)
            n_smoothed_gold += 1
    assert monthly_gold.notna().all(), 'gap in gold monthly series'
    print(f'gold: {n_smoothed_gold} years pegged/smoothed, '
          f'{len(years) - n_smoothed_gold} years real monthly (LBMA)')

    # --------------------------------------------------- home cash (annual -> monthly)
    monthly_cash = pd.Series(index=months, dtype=float)
    for y in years:
        sel = [p for p in months if p.year == y]
        monthly_cash.loc[sel] = smooth(float(home_cash_rate.loc[y]))
    assert monthly_cash.notna().all(), 'gap in home cash monthly series'

    # Round monthly series to the emitted precision BEFORE compounding annual arrays
    # so compounding 12 monthly figures reproduces the emitted annual array exactly.
    monthly_us = monthly_us.round(DEC)
    monthly_exus = monthly_exus.round(DEC)
    monthly_gold = monthly_gold.round(DEC)
    monthly_cash = monthly_cash.round(DEC)
    us_usd_monthly = us_usd_monthly_all.reindex(months).round(DEC)

    def to_annual(monthly: pd.Series) -> np.ndarray:
        return np.array([np.prod(1.0 + monthly[[p for p in months if p.year == y]].values) - 1.0
                         for y in years])

    us_home_a = to_annual(monthly_us)
    exus_home_a = to_annual(monthly_exus)
    us_usd_a = to_annual(us_usd_monthly)
    gold_home_a = to_annual(monthly_gold)
    cash_home_a = to_annual(monthly_cash)

    cpi_dec = cpi[cpi.index.month == 12]
    cpi_dec.index = cpi_dec.index.year
    home_inf_a = np.array([cpi_dec[y] / cpi_dec[y - 1] - 1.0 for y in years])

    # Real home-currency appreciation beyond Relative PPP over the full sample:
    #   (1 + FX drift) = (1 + PPP-implied drift) * (1 - a)
    us_cpi_dec = us_cpi[us_cpi.index.month == 12]
    us_cpi_dec.index = us_cpi_dec.index.year
    n_years = len(years)
    fx_drift = (fx_dec[years[-1]] / fx_dec[years[0] - 1]) ** (1.0 / n_years) - 1.0
    ppp_drift = ((cpi_dec[years[-1]] / cpi_dec[years[0] - 1])
                 / (us_cpi_dec[years[-1]] / us_cpi_dec[years[0] - 1])) ** (1.0 / n_years) - 1.0
    real_appreciation = round(1.0 - (1.0 + fx_drift) / (1.0 + ppp_drift), 4)
    print(f'USD/{ccy} drift {fx_drift*100:.2f}%/yr, PPP-implied {ppp_drift*100:.2f}%/yr '
          f'-> real {ccy} appreciation beyond PPP {real_appreciation*100:.2f}%/yr')

    print(f'\nUS   {ccy}: CAGR {np.prod(1+us_home_a)**(1/n_years)*100-100:6.2f}%  '
          f'ann.vol {us_home_a.std(ddof=1)*100:5.2f}%  monthly vol {monthly_us.std(ddof=1)*100:.2f}%')
    print(f'exUS {ccy}: CAGR {np.prod(1+exus_home_a)**(1/n_years)*100-100:6.2f}%  '
          f'ann.vol {exus_home_a.std(ddof=1)*100:5.2f}%  monthly vol {monthly_exus.std(ddof=1)*100:.2f}%')
    print(f'gold {ccy}: CAGR {np.prod(1+gold_home_a)**(1/n_years)*100-100:6.2f}%  '
          f'ann.vol {gold_home_a.std(ddof=1)*100:5.2f}%')
    print(f'cash {ccy}: CAGR {np.prod(1+cash_home_a)**(1/n_years)*100-100:6.2f}%  '
          f'ann.vol {cash_home_a.std(ddof=1)*100:5.2f}%')
    print(f'{"CH" if ccy == "CHF" else "AT"} CPI  : CAGR {np.prod(1+home_inf_a)**(1/n_years)*100-100:6.2f}%')
    pre = years < EXUS_REAL_FROM
    print(f'corr(US,exUS) pre-1970 = {np.corrcoef(us_home_a[pre], exus_home_a[pre])[0,1]:.3f}')
    print(f'corr(US,gold)          = {np.corrcoef(us_home_a, gold_home_a)[0,1]:.3f}')

    if ccy == 'CHF':
        t_infl_name = 'HISTORIC_SWISS_INFLATION'
        t_ppp_kw = 'real_chf_appreciation'
        t_cash_comment = '# CHF cash, retail savings-deposit yield (JST CHE bill_rate pre-1933, SNB savings deposits 1933+).'
        t_ppp_comment = (
            f'# Historical real CHF appreciation beyond Relative Purchasing Power Parity\n'
            f'# ({years[0]}-{years[-1]}), derived at build time from data/usd_chf.csv, data/ch_inflation.csv\n'
            f'# and data/us_cpi.csv. USD/CHF drifted {fx_drift*100:.2f}%/yr while the Swiss-vs-US CPI\n'
            f'# differential implied {ppp_drift*100:.2f}%/yr, leaving a -{real_appreciation*100:.2f}%/yr excess\n'
            f'# real FX drag on foreign-priced assets. Setting real_chf_appreciation=0.0 removes it.'
        )
        t_extra_arrays = ''
        header = f'''# ============================================================================
# GENERATED FILE - do not edit by hand.
# Regenerate with: python scripts/build_historic_returns.py
# (run scripts/fetch_source_data.py first to refresh raw sources; pass --refresh to re-download)
# ============================================================================
#
# CHF historic return data ({START_YEAR}-{last_year}). Runtime helpers live in
# `src/historic_returns_common.py`.
#
# Sources:
# 1. US Stocks       -- data/us_stocks.csv (month-end S&P 500 TR in USD, real monthly).
# 2. Non-US Equities -- data/jst_exus_usd.csv (JST R6 real-GDP-weighted ex-US, {START_YEAR}-{EXUS_REAL_FROM - 1},
#                       smoothed annual) spliced with data/ex_us_stocks.csv ({EXUS_REAL_FROM}-{last_year}, real monthly).
# 3. USD/CHF         -- data/usd_chf.csv (SNB pre-1971, FRED DEXSZUS month-end 1971+).
# 4. Swiss CPI       -- data/ch_inflation.csv (FSO/BFS LIK via SNB cube plkopr, D0=LD2010100).
# 5. Gold            -- data/gold_usd.csv (legacy pre-{GOLD_REAL_FROM} smoothed annual, LBMA PM fix {GOLD_REAL_FROM}+).
# 6. CHF Cash        -- data/ch_cash_rate.csv retail_rate (JST bill_rate pre-1933, SNB zikrepro 1933+).
# 7. US CPI          -- data/us_cpi.csv (build-time PPP residual only).
'''
    else:
        t_infl_name = 'HISTORIC_AUSTRIAN_INFLATION'
        t_ppp_kw = 'real_eur_appreciation'
        t_cash_comment = (
            f'# EUR cash. {years[0]}-{SWISS_PROXY_LAST_YEAR}: Swiss savings rate (SWISS DATA); '
            f'{SWISS_PROXY_LAST_YEAR + 1}-{CASH_SWISS_PROXY_LAST_YEAR}: Swiss savings rate\n'
            f'# translated to EUR under relative PPP (SWISS DATA); {CASH_SWISS_PROXY_LAST_YEAR + 1}+: '
            f'ECB MIR Austrian household deposits, agreed maturity <= 1y.'
        )
        t_ppp_comment = (
            f'# Historical real EUR appreciation beyond Relative Purchasing Power Parity\n'
            f'# ({years[0]}-{years[-1]}), derived at build time from the composite EUR/USD and inflation series\n'
            f'# and data/us_cpi.csv. USD/EUR drifted {fx_drift*100:.2f}%/yr while the home-vs-US CPI\n'
            f'# differential implied {ppp_drift*100:.2f}%/yr, leaving a -{real_appreciation*100:.2f}%/yr excess\n'
            f'# real FX drag on foreign-priced assets. Setting real_eur_appreciation=0.0 removes it.\n'
            f'# The {years[0]}-{SWISS_PROXY_LAST_YEAR} segment is PPP-neutral by construction, so the whole residual\n'
            f'# comes from the {SWISS_PROXY_LAST_YEAR + 1}-{years[-1]} market-rate segment.'
        )
        swiss_flag = {y: y <= SWISS_PROXY_LAST_YEAR for y in years}
        cash_flag = {y: y <= CASH_SWISS_PROXY_LAST_YEAR for y in years}
        t_extra_arrays = f'''
# SWISS-DATA STAND-INS (PRD §6.4.F). True where that calendar year's inflation
# (HISTORIC_AUSTRIAN_INFLATION) is the Swiss CPI, its EUR Cash return is the Swiss savings
# rate and its EUR/USD rate is PPP-implied rather than observed ({years[0]}-{SWISS_PROXY_LAST_YEAR}).
SWISS_PROXY_LAST_YEAR = {SWISS_PROXY_LAST_YEAR}
HISTORIC_YEAR_IS_SWISS_PROXY = np.array([
{fmt_bool(swiss_flag, years)}
])

# True where that calendar year's EUR Cash return is derived from the Swiss savings rate
# (as-is to {SWISS_PROXY_LAST_YEAR}, translated to EUR under relative PPP to {CASH_SWISS_PROXY_LAST_YEAR}).
CASH_SWISS_PROXY_LAST_YEAR = {CASH_SWISS_PROXY_LAST_YEAR}
HISTORIC_YEAR_CASH_IS_SWISS_PROXY = np.array([
{fmt_bool(cash_flag, years)}
])
'''
        header = f'''# ============================================================================
# GENERATED FILE - do not edit by hand.
# Regenerate with: python scripts/build_historic_returns.py --currency EUR
# (run scripts/fetch_source_data.py and scripts/fetch_source_data_at.py first)
# ============================================================================
#
# EUR historic return data for Austria ({START_YEAR}-{last_year}). Runtime helpers
# live in `src/historic_returns_common.py`.
#
# SWISS DATA STANDS IN FOR AUSTRIA BEFORE 1958 (and for cash before 2000):
#   {years[0]}-{SWISS_PROXY_LAST_YEAR}: Swiss CPI, Swiss savings rate, PPP-implied EUR/USD (HISTORIC_YEAR_IS_SWISS_PROXY).
#   {SWISS_PROXY_LAST_YEAR + 1}-{CASH_SWISS_PROXY_LAST_YEAR}: Swiss savings rate PPP-translated to EUR (HISTORIC_YEAR_CASH_IS_SWISS_PROXY).
#   {SWISS_PROXY_LAST_YEAR + 1}+ FX/CPI: BIS WS_XRU EUR/USD, Statistik Austria VPI 1958 (BIS chained pre-Dec 1959).
#   {CASH_SWISS_PROXY_LAST_YEAR + 1}+ Cash: ECB MIR Austrian household deposits <= 1y (data/at_cash_rate.csv).
'''

    code = f'''{header}
import numpy as np

from .historic_returns_common import (
    ASSET_BITCOIN,
    ASSET_CASH as ASSET_{ccy}_CASH,
    ASSET_GOLD,
    ASSET_NON_US_STOCKS,
    ASSET_US_STOCKS,
    BITCOIN_NOMINAL_MEAN,
    BITCOIN_VOL,
    DEFAULT_BTC_EQUITY_CORR,
    FOREIGN_ASSET_COLS,
    NUM_ASSETS,
    POLITIS_WHITE_BLOCK_YEARS,
    HistoricDataset,
    compute_effective_sample_size,
)

HISTORIC_YEARS = np.array([
{fmt(years, per_line=12, dec=0).replace(".", "")}
])

# ---------------------------------------------------------------------------
# MONTHLY series (length = len(HISTORIC_YEARS) * 12), January {years[0]} onward.
# ---------------------------------------------------------------------------

# US equities, total return, {ccy}. Real month-end data throughout.
MONTHLY_US_{ccy} = np.array([
{fmt(monthly_us.values)}
])

# Non-US equities, total return, {ccy}. JST (smoothed) before {EXUS_REAL_FROM}, real monthly after.
MONTHLY_NON_US_{ccy} = np.array([
{fmt(monthly_exus.values)}
])

{t_cash_comment}
MONTHLY_CASH_{ccy} = np.array([
{fmt(monthly_cash.values)}
])

# Gold, {ccy}. Pegged/smoothed before {GOLD_REAL_FROM}, real LBMA month-end after.
MONTHLY_GOLD_{ccy} = np.array([
{fmt(monthly_gold.values)}
])

# ---------------------------------------------------------------------------
# ANNUAL series, derived by compounding the monthly series above.
# ---------------------------------------------------------------------------

HISTORIC_RETURNS_US_{ccy} = np.array([
{fmt(us_home_a)}
])

HISTORIC_RETURNS_NON_US_{ccy} = np.array([
{fmt(exus_home_a)}
])

HISTORIC_RETURNS_CASH_{ccy} = np.array([
{fmt(cash_home_a)}
])

HISTORIC_RETURNS_US_USD = np.array([
{fmt(us_usd_a)}
])

HISTORIC_RETURNS_GOLD_{ccy} = np.array([
{fmt(gold_home_a)}
])

{t_infl_name} = np.array([
{fmt(home_inf_a)}
])
{t_extra_arrays}
{t_ppp_comment}
HISTORIC_REAL_{ccy}_APPRECIATION = {real_appreciation:.4f}

DATASET = HistoricDataset(
    years=HISTORIC_YEARS,
    monthly_us=MONTHLY_US_{ccy},
    monthly_non_us=MONTHLY_NON_US_{ccy},
    monthly_cash=MONTHLY_CASH_{ccy},
    monthly_gold=MONTHLY_GOLD_{ccy},
    inflation={t_infl_name},
    real_appreciation=HISTORIC_REAL_{ccy}_APPRECIATION,
    ppp_param_name="{t_ppp_kw}",
)


def ppp_adjusted_annual_returns(annual_returns: np.ndarray, {t_ppp_kw}: float) -> np.ndarray:
    """Annual {ccy} returns of a foreign-priced sleeve under a target real {ccy} appreciation beyond PPP."""
    return DATASET.ppp_adjusted_annual_returns(annual_returns, {t_ppp_kw})


def get_historic_return_matrix(
    duration_years: int,
    seed: int = 42,
    {t_ppp_kw}: float | None = None,
    btc_equity_corr: float = DEFAULT_BTC_EQUITY_CORR,
    btc_mean: float = BITCOIN_NOMINAL_MEAN,
    btc_vol: float = BITCOIN_VOL,
) -> np.ndarray:
    """Contiguous historical cohort return matrix of shape `(num_runs, duration_years * 12, 5)`."""
    return DATASET.get_return_matrix(
        duration_years,
        seed=seed,
        real_fx_appreciation={t_ppp_kw},
        btc_equity_corr=btc_equity_corr,
        btc_mean=btc_mean,
        btc_vol=btc_vol,
    )


def get_historic_inflation_matrix(duration_years: int) -> np.ndarray:
    """Contiguous historical cohort annual inflation matrix of shape `(num_runs, duration_years)`."""
    return DATASET.get_inflation_matrix(duration_years)


def generate_bootstrapped_data(
    num_runs: int,
    duration_years: int,
    seed: int = 42,
    block_size_years: int = POLITIS_WHITE_BLOCK_YEARS,
    {t_ppp_kw}: float | None = None,
    btc_equity_corr: float = DEFAULT_BTC_EQUITY_CORR,
    btc_mean: float = BITCOIN_NOMINAL_MEAN,
    btc_vol: float = BITCOIN_VOL,
) -> tuple[np.ndarray, np.ndarray]:
    """Jointly generates Politis-Romano stationary-bootstrap return and inflation matrices."""
    return DATASET.generate_bootstrapped_data(
        num_runs,
        duration_years,
        seed=seed,
        block_size_years=block_size_years,
        real_fx_appreciation={t_ppp_kw},
        btc_equity_corr=btc_equity_corr,
        btc_mean=btc_mean,
        btc_vol=btc_vol,
    )
'''

    with open(src_file, 'w') as f:
        f.write(code)
    print(f'\nWrote {src_file}')
    return src_file


def main() -> None:
    parser = argparse.ArgumentParser(description='Build the generated historic return module.')
    parser.add_argument('--currency', choices=('CHF', 'EUR'), default='CHF',
                        help='CHF -> src/historic_returns.py (default), EUR -> src/historic_returns_eur.py')
    parser.add_argument('--output', default=None,
                        help='write the generated module here instead (used by the in-sync test)')
    args = parser.parse_args()
    build(currency=args.currency, output=args.output)


if __name__ == '__main__':
    main()

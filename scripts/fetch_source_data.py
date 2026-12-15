"""Fetch and normalise external source data for the Swiss / base return series.

Network step (cached in `.cache/`; pass `--refresh` to re-download). Run before `build_historic_returns.py`.

Produces, in data/:
  usd_chf.csv       month-end USD/CHF        1914-present  (SNB pre-1971, FRED DEXSZUS after)
  gold_usd.csv      month-end gold USD/oz    1871-present  (legacy series pre-1968, LBMA PM fix after)
  jst_exus_usd.csv  annual ex-US equity TR   1900-1969     (real-GDP weighted via rgdpmad*pop, JST R6)
  ch_inflation.csv  monthly Swiss CPI (LIK)  1921-present  (SNB cube plkopr, LD2010100, FSO/BFS)
  ch_cash_rate.csv  annual CHF cash rates    1900-present  (retail: JST CHE bill_rate pre-1933, SNB savings
                                                            deposit rate 1933+; wholesale: JST + SNB SARON)
  us_cpi.csv        monthly US CPI-U         1871-present  (legacy pre-1913 leg kept from data/us_cpi.csv,
                                                            FRED CPIAUCNS after)

Sources (all free):
  FRED  DEXSZUS  https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXSZUS
  FRED  CPIAUCNS https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS
  SNB   devkum   https://data.snb.ch/api/cube/devkum/data/csv/en
  SNB   plkopr   https://data.snb.ch/api/cube/plkopr/data/csv/en  (D0=LD2010100: Swiss CPI; Dec 2025=100 despite legacy code)
  SNB   zikrepro https://data.snb.ch/api/cube/zikrepro/data/csv/en  (D1=S1: private-client savings deposits)
  LBMA           https://prices.lbma.org.uk/json/gold_pm.json
  JST R6         https://www.macrohistory.net/app/download/9834512469/JSTdatasetR6.xlsx
                 (the file is a Stata .dta despite the name; read with pd.read_stata)
"""
import argparse
import io
import json
import os

import numpy as np
import pandas as pd

from _fetch_common import DATA, LAST_YEAR, fetch, parse_snb_csv, write_monthly

FRED_DEXSZUS = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXSZUS'
FRED_CPIAUCNS = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS'
SNB_DEVKUM = 'https://data.snb.ch/api/cube/devkum/data/csv/en'
SNB_CPI = 'https://data.snb.ch/api/cube/plkopr/data/csv/en'
SNB_SAVINGS = 'https://data.snb.ch/api/cube/zikrepro/data/csv/en?dimSel=D0(M),D1(S1)&fromDate=1900-01'
LBMA_GOLD = 'https://prices.lbma.org.uk/json/gold_pm.json'
JST_R6 = 'https://www.macrohistory.net/app/download/9834512469/JSTdatasetR6.xlsx'

# JST country-years where a German currency reform (1923-24 Rentenmark hyperinflation;
# 1948-49 Reichsmark -> D-Mark 10:1 conversion) puts `eq_tr` and annual-average `xrusd`
# on incompatible currency units across the year boundary, producing paired +830%/-87%
# and -87%/+702% USD artefacts. Excluding both paired years removes the artefacts without
# survivorship bias.
JST_CURRENCY_REFORM_EXCLUSIONS = {('DEU', 1923), ('DEU', 1924), ('DEU', 1948), ('DEU', 1949)}


def month_end(df: pd.DataFrame, date_col: str, val_col: str) -> pd.Series:
    df = df.dropna(subset=[val_col]).sort_values(date_col)
    return df.groupby(df[date_col].dt.to_period('M'))[val_col].last()


def main() -> None:
    parser = argparse.ArgumentParser(description='Fetch and normalise Swiss / base historical source data.')
    parser.add_argument('--refresh', action='store_true', help='Re-download cached upstream files.')
    refresh = parser.parse_args().refresh

    # --------------------------------------------------------------------------
    print('1. USD/CHF')
    fred = pd.read_csv(io.StringIO(fetch(FRED_DEXSZUS, 'dexszus.csv', refresh=refresh)), na_values=['.'])
    fred.columns = ['date', 'rate']
    fred['date'] = pd.to_datetime(fred.date)
    fx_modern = month_end(fred, 'date', 'rate')
    print(f'   FRED month-end: {fx_modern.index.min()} -> {fx_modern.index.max()} ({len(fx_modern)})')

    rows = parse_snb_csv(
        fetch(SNB_DEVKUM, 'snb_devkum.csv', refresh=refresh),
        lambda p: (p[0], float(p[3])) if len(p) >= 4 and p[1] == 'M0' and p[2] == 'USD1' and p[3] else None,
    )
    snb = pd.DataFrame(rows, columns=['ym', 'rate']).drop_duplicates('ym')
    snb['ym'] = pd.PeriodIndex(snb.ym, freq='M')
    fx_old = snb.set_index('ym').rate
    fx_old = fx_old[fx_old.index < pd.Period('1971-01', 'M')]
    print(f'   SNB monthly avg (peg era): {fx_old.index.min()} -> {fx_old.index.max()} ({len(fx_old)})')

    fx = pd.concat([fx_old, fx_modern]).sort_index()
    fx = fx[~fx.index.duplicated(keep='last')]
    write_monthly(fx, 'usd_chf.csv', '%.4f')

    # --------------------------------------------------------------------------
    print('2. Gold (USD/oz)')
    lb = json.loads(fetch(LBMA_GOLD, 'lbma_gold.json', refresh=refresh))
    g = pd.DataFrame([{'date': r['d'], 'usd': r['v'][0]} for r in lb if r.get('v') and r['v'][0]])
    g['date'] = pd.to_datetime(g.date)
    gold_modern = month_end(g, 'date', 'usd')
    print(f'   LBMA PM fix: {gold_modern.index.min()} -> {gold_modern.index.max()} ({len(gold_modern)})')

    # Pre-1968 legacy gold leg lives in data/gold_usd.csv (before LBMA's 1968-04 start).
    gold_path = os.path.join(DATA, 'gold_usd.csv')
    if os.path.exists(gold_path):
        lg = pd.read_csv(gold_path, header=None, names=['m', 'y', 'v'])
        lg['ym'] = pd.PeriodIndex(pd.to_datetime(dict(year=lg.y, month=lg.m, day=1)), freq='M')
        gold_old = lg.set_index('ym').v
        gold_old = gold_old[gold_old.index < pd.Period('1968-04', 'M')]
        print(f'   legacy pre-1968 leg from gold_usd.csv ({len(gold_old)} months)')
        gold = pd.concat([gold_old, gold_modern]).sort_index()
    else:
        print('   WARNING: no legacy pre-1968 gold source found; series starts 1968-04')
        gold = gold_modern
    gold = gold[~gold.index.duplicated(keep='last')]
    write_monthly(gold, 'gold_usd.csv', '%.4f')

    # --------------------------------------------------------------------------
    print('3. Swiss CPI (monthly, SNB plkopr / FSO LIK)')
    cpi_rows = parse_snb_csv(
        fetch(SNB_CPI, 'snb_plkopr.csv', refresh=refresh),
        lambda p: (p[0], float(p[2])) if len(p) >= 3 and p[1] == 'LD2010100' and p[2] else None,
    )
    ch_cpi_df = pd.DataFrame(cpi_rows, columns=['ym', 'v']).drop_duplicates('ym')
    ch_cpi_df['ym'] = pd.PeriodIndex(ch_cpi_df.ym, freq='M')
    ch_cpi = ch_cpi_df.set_index('ym').v.sort_index()
    expected_months = pd.period_range('1921-01', f'{LAST_YEAR}-12', freq='M')
    assert ch_cpi.reindex(expected_months).notna().all(), 'gap in SNB plkopr Swiss CPI series'
    write_monthly(ch_cpi, 'ch_inflation.csv', '%.4f')

    # --------------------------------------------------------------------------
    print('4. JST ex-US equities (annual, USD, real-GDP weighted)')
    raw = fetch(JST_R6, 'JSTdatasetR6.dta', binary=True, refresh=refresh)
    jst = pd.read_stata(io.BytesIO(raw))
    print(f'   JST R6: {jst.shape[0]} rows, {jst.country.nunique()} countries, '
          f'{int(jst.year.min())}-{int(jst.year.max())}')

    d = jst[['year', 'country', 'iso', 'eq_tr', 'xrusd', 'rgdpmad', 'pop', 'cpi']].copy()
    # eq_tr is nominal, in LOCAL currency. xrusd = local currency units per USD.
    # A USD investor's return = (1 + eq_tr_local) * (xrusd_{t-1} / xrusd_t) - 1
    d['fx_vs_usd'] = d.groupby('country', observed=True).xrusd.transform(lambda s: s.shift(1) / s - 1)
    d['tr_usd'] = (1.0 + d.eq_tr) * (1.0 + d.fx_vs_usd) - 1.0
    # Weight by PPP-comparable Maddison real GDP (rgdpmad * pop), NOT nominal local-currency `gdp`
    # (which has incompatible currency units across countries).
    d['real_gdp'] = d['rgdpmad'] * d['pop']

    exus = d[(d.iso != 'USA')].dropna(subset=['tr_usd', 'real_gdp'])
    exus = exus[(exus.year >= 1900) & (exus.year <= 1969)]
    excluded = exus.apply(lambda r: (r.iso, int(r.year)) in JST_CURRENCY_REFORM_EXCLUSIONS, axis=1)
    exus = exus[~excluded]
    agg = exus.groupby('year').apply(
        lambda x: pd.Series({
            'tr_usd': np.average(x.tr_usd, weights=x.real_gdp),
            'n_countries': len(x),
        }), include_groups=False)
    agg = agg.reset_index()
    agg['year'] = agg.year.astype(int)
    agg['n_countries'] = agg.n_countries.astype(int)
    agg.to_csv(os.path.join(DATA, 'jst_exus_usd.csv'), index=False, float_format='%.6f')
    print(f'   -> data/jst_exus_usd.csv  {agg.year.min()}-{agg.year.max()} '
          f'({len(agg)} years, {agg.n_countries.min()}-{agg.n_countries.max()} countries/yr)')
    cagr = np.prod(1 + agg.tr_usd) ** (1 / len(agg)) - 1
    print(f'      nominal USD CAGR {cagr*100:.2f}%, vol {agg.tr_usd.std(ddof=1)*100:.2f}%')
    print('      worst years: '
          + ', '.join(f'{int(r.year)} {r.tr_usd*100:.1f}%'
                      for r in agg.nsmallest(3, 'tr_usd').itertuples()))

    # Cross-check: JST Swiss CPI vs SNB/FSO series on the overlap.
    ch = jst[jst.iso == 'CHE'][['year', 'cpi']].dropna()
    fso_dec = ch_cpi[ch_cpi.index.month == 12].copy()
    fso_dec.index = fso_dec.index.year
    j = ch.set_index('year').cpi
    common = sorted(set(j.index.astype(int)) & set(fso_dec.index))
    a = j.loc[common].pct_change().dropna()
    b = fso_dec.loc[common].pct_change().dropna()
    print(f'   JST vs FSO Swiss CPI on {len(common)} overlapping years: '
          f'corr={a.corr(b):.4f}, mean abs diff={np.abs(a-b).mean()*100:.3f}pp')

    # --------------------------------------------------------------------------
    print('5. Swiss short-term cash rate (annual, CHF)')
    che_cash = jst[(jst.iso == 'CHE') & (jst.year >= 1900)][['year', 'bill_rate']].dropna().copy()
    che_cash['year'] = che_cash['year'].astype(int)
    che_cash = che_cash.rename(columns={'bill_rate': 'wholesale_rate'})

    # Spliced 2021-2025 time-weighted SNB policy / SARON money-market rates (wholesale reference only)
    snb_modern_cash = pd.DataFrame([
        {'year': 2021, 'wholesale_rate': -0.0075},
        {'year': 2022, 'wholesale_rate': -0.0024},
        {'year': 2023, 'wholesale_rate': 0.0154},
        {'year': 2024, 'wholesale_rate': 0.0135},
        {'year': 2025, 'wholesale_rate': 0.0018},
    ])
    cash_df = pd.concat([che_cash, snb_modern_cash], ignore_index=True).drop_duplicates('year', keep='last').sort_values('year')

    sav_rows = parse_snb_csv(
        fetch(SNB_SAVINGS, 'snb_zikrepro_savings.csv', refresh=refresh),
        lambda p: (int(p[0][:4]), float(p[3]) / 100.0) if len(p) >= 4 and p[1] == 'M' and p[2] == 'S1' and p[3] else None,
    )
    sav = pd.DataFrame(sav_rows, columns=['year', 'rate'])
    sav = sav[sav.year <= LAST_YEAR]
    months_per_year = sav.groupby('year').size()
    full_years = months_per_year[months_per_year == 12].index
    savings_annual = sav[sav.year.isin(full_years)].groupby('year').rate.mean()
    print(f'   SNB savings deposits: {savings_annual.index.min()}-{savings_annual.index.max()} '
          f'({len(savings_annual)} full years), mean {savings_annual.mean()*100:.2f}%')
    assert (savings_annual >= 0).all(), 'negative savings deposit rate'
    cash_df = cash_df.set_index('year')
    all_cash_years = sorted(set(cash_df.index) | set(savings_annual.index))
    cash_df = cash_df.reindex(all_cash_years)
    cash_df['retail_rate'] = cash_df['wholesale_rate']  # pre-1933: JST (== savings rate in that era)
    cash_df.loc[savings_annual.index, 'retail_rate'] = savings_annual
    common_cash = cash_df.dropna(subset=['wholesale_rate']).index.intersection(savings_annual.index)
    pre = cash_df.index[(cash_df.index < 1969) & cash_df.index.isin(common_cash)]
    print(f'   JST bill_rate vs SNB savings, {pre.min()}-{pre.max()}: mean abs diff '
          f'{(cash_df.loc[pre, "wholesale_rate"] - savings_annual.loc[pre]).abs().mean()*100:.3f}pp')
    cash_df = cash_df.reset_index()
    cash_df.to_csv(os.path.join(DATA, 'ch_cash_rate.csv'), index=False, float_format='%.6f')
    print(f'   -> data/ch_cash_rate.csv  {cash_df.year.min()}-{cash_df.year.max()} ({len(cash_df)} years)')

    # --------------------------------------------------------------------------
    print('6. US CPI-U (monthly, build-time PPP derivation only)')
    cpi = pd.read_csv(io.StringIO(fetch(FRED_CPIAUCNS, 'cpiaucns.csv', refresh=refresh)), na_values=['.'])
    cpi.columns = ['date', 'v']
    cpi['date'] = pd.to_datetime(cpi.date)
    cpi = cpi.dropna()
    cpi_modern = pd.Series(cpi.v.values, index=pd.PeriodIndex(cpi.date, freq='M'))
    print(f'   FRED CPIAUCNS: {cpi_modern.index.min()} -> {cpi_modern.index.max()} ({len(cpi_modern)})')
    # 1871-1912 predates the BLS index; keep the pre-1913 leg already in data/us_cpi.csv.
    us_cpi_path = os.path.join(DATA, 'us_cpi.csv')
    if os.path.exists(us_cpi_path):
        legacy = pd.read_csv(us_cpi_path, header=None, names=['m', 'y', 'v'])
        legacy.index = pd.PeriodIndex(pd.to_datetime(dict(year=legacy.y, month=legacy.m, day=1)), freq='M')
        us_cpi = pd.concat([legacy.v[legacy.index < cpi_modern.index.min()], cpi_modern]).sort_index()
    else:
        us_cpi = cpi_modern.sort_index()
    write_monthly(us_cpi, 'us_cpi.csv', '%.3f')
    print('\nDone.')


if __name__ == '__main__':
    main()

"""Shared helpers for `scripts/fetch_source_data.py` and `scripts/fetch_source_data_at.py`."""
import os
import time
import urllib.error
import urllib.request

import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.path.join(BASE, 'data')
CACHE = os.path.join(BASE, '.cache')
LAST_YEAR = 2025  # last complete calendar year carried by the simulator


def fetch(url: str, name: str, *, binary: bool = False, attempts: int = 4, refresh: bool = False):
    """Download with retry/backoff and an atomic local cache write."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not refresh and os.path.exists(path) and os.path.getsize(path) > 0:
        print(f'  [cache] {name}')
    else:
        print(f'  [fetch] {name} <- {url}')
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        tmp_path = f'{path}.tmp.{os.getpid()}'
        for attempt in range(1, attempts + 1):
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    payload = r.read()
                if not payload:
                    raise urllib.error.URLError('empty response')
                with open(tmp_path, 'wb') as f:
                    f.write(payload)
                os.replace(tmp_path, path)
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as e:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                if attempt == attempts:
                    raise
                print(f'    attempt {attempt} failed ({e}); retrying in {10 * attempt}s')
                time.sleep(10 * attempt)
    if binary:
        with open(path, 'rb') as f:
            return f.read()
    with open(path, encoding='utf-8', errors='replace') as f:
        return f.read()


def write_monthly(series: pd.Series, filename: str, float_format: str) -> None:
    """Write a monthly Period-indexed Series to `data/<filename>` (`month,year,value`, no header)."""
    series = series[series.index.year <= LAST_YEAR]
    out = pd.DataFrame({'month': series.index.month, 'year': series.index.year, 'v': series.values})
    out.to_csv(os.path.join(DATA, filename), index=False, header=False, float_format=float_format)
    print(f'   -> data/{filename}  {series.index.min()} - {series.index.max()}  ({len(series)} months)')


def parse_snb_csv(text: str, row_filter) -> list:
    """Parse an SNB semicolon-delimited cube CSV after its `Date` header row."""
    rows, started = [], False
    for line in text.splitlines():
        parts = [x.strip('"').strip() for x in line.split(';')]
        if not started:
            started = parts[:1] == ['Date']
            continue
        parsed = row_filter(parts)
        if parsed is not None:
            rows.append(parsed)
    return rows

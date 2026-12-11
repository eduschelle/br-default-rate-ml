"""
IBGE SIDRA ingestion — unemployment rate (taxa de desocupação, PNAD Contínua).

SIDRA REST shape (confirmed live):

    https://apisidra.ibge.gov.br/values/t/{table}/n1/1/v/{var}/p/all

returns a JSON array where:
  * element [0] is a HEADER describing each field (we drop it),
  * each following element is a row with:
      - "V"   = value (string, dot decimal, e.g. "5.3")
      - "D3C" = period code "yyyymm" where mm is the LAST month of the
                rolling quarter (e.g. 202608 = jun-jul-ago 2026 -> Aug 2026).

IMPORTANT (leakage): PNADC is a rolling-quarter indicator published with a
~1-month lag. We store it dated at the quarter-ENDING month here; the feature
step is responsible for respecting the publication lag so the model never
"sees the future". We ingest faithfully; we enforce timing downstream.
"""

from __future__ import annotations

import pandas as pd
import requests

SIDRA_URL = "https://apisidra.ibge.gov.br/values/t/{table}/n1/1/v/{var}/p/all"
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "ml-bacen/0.1 (learning project)"})


def fetch_unemployment(table: int, variable: int, timeout: int = 60) -> pd.DataFrame:
    """Return tidy DataFrame [date, value] of the unemployment rate (%)."""
    url = SIDRA_URL.format(table=table, var=variable)
    r = _SESSION.get(url, timeout=timeout)
    r.raise_for_status()
    rows = r.json()

    records = rows[1:]  # drop the header row
    df = pd.DataFrame(records)[["D3C", "V"]].rename(columns={"D3C": "period", "V": "value"})
    # "202608" -> 2026-08-01 (first day of the quarter-ending month).
    df["date"] = pd.to_datetime(df["period"], format="%Y%m")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[["date", "value"]].dropna().drop_duplicates("date").sort_values("date")
    return df.reset_index(drop=True)

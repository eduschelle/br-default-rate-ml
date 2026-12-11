"""
BACEN SGS ingestion.

The SGS (Sistema Gerenciador de Séries Temporais) exposes every series at:

    https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados
        ?formato=json&dataInicial=dd/mm/yyyy&dataFinal=dd/mm/yyyy

and returns a JSON list like: [{"data": "01/03/2011", "valor": "5.04"}, ...]

Two gotchas we handle here (both are classic ingestion lessons):

1. DAILY series (e.g. Selic meta, code 432) are limited by the API to a
   ~10-year window per request. If you ask for 15 years you get an error or a
   truncated response. We therefore CHUNK every request into <=9-year windows
   and concatenate. Monthly series are unaffected but chunking them is harmless.

2. Transient network/5xx errors happen. We RETRY with backoff so a single
   hiccup doesn't kill a 13-series ingestion.

The decimal separator in `valor` is a dot (confirmed from the live API), and
dates are dd/mm/yyyy. We normalize both into proper types.
"""

from __future__ import annotations

import time
from datetime import date, datetime

import pandas as pd
import requests

SGS_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "ml-bacen/0.1 (learning project)"})


def _fmt(d: date) -> str:
    """BACEN wants dd/mm/yyyy."""
    return d.strftime("%d/%m/%Y")


def _chunks(start: date, end: date, years: int = 9):
    """Yield (chunk_start, chunk_end) windows no longer than `years`."""
    cur = start
    while cur <= end:
        stop = date(min(cur.year + years, end.year), 12, 31)
        if stop > end:
            stop = end
        yield cur, stop
        # next window starts the day after this one ended
        stop_next = date(stop.year + 1, 1, 1)
        cur = stop_next


def fetch_series(code: int, start: str, end: str | None = None,
                 retries: int = 3, pause: float = 1.0) -> pd.DataFrame:
    """
    Download one SGS series as a tidy DataFrame: columns [date, value].

    `start`/`end` are ISO 'yyyy-mm-dd' strings (end defaults to today).
    Raises on repeated failure — we'd rather fail loudly than ingest silently
    incomplete data (a reproducibility principle).
    """
    start_d = datetime.strptime(start, "%Y-%m-%d").date()
    end_d = date.today() if end is None else datetime.strptime(end, "%Y-%m-%d").date()

    frames: list[pd.DataFrame] = []
    for c_start, c_end in _chunks(start_d, end_d):
        params = {"formato": "json", "dataInicial": _fmt(c_start), "dataFinal": _fmt(c_end)}
        url = SGS_URL.format(code=code)

        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                r = _SESSION.get(url, params=params, timeout=30)
                r.raise_for_status()
                data = r.json()  # list of {"data", "valor"}
                if data:
                    frames.append(pd.DataFrame(data))
                break
            except Exception as e:  # noqa: BLE001 — we re-raise after retries
                last_err = e
                if attempt < retries:
                    time.sleep(pause * attempt)  # linear backoff
        else:
            raise RuntimeError(f"SGS {code}: failed after {retries} tries") from last_err

    if not frames:
        return pd.DataFrame(columns=["date", "value"])

    df = pd.concat(frames, ignore_index=True)
    # Normalize types: dd/mm/yyyy -> datetime; dot-decimal string -> float.
    df["date"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
    df["value"] = pd.to_numeric(df["valor"], errors="coerce")
    df = df[["date", "value"]].dropna().drop_duplicates("date").sort_values("date")
    return df.reset_index(drop=True)

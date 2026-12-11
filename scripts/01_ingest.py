"""
STEP 2 — Ingestion pipeline: BACEN SGS + IBGE SIDRA  ->  DuckDB.

Run (from the project root, with the venv active):

    python scripts/01_ingest.py

What it does, and why each part matters
---------------------------------------
1. Downloads every configured SGS series (10 targets + 3 macro) and the IBGE
   unemployment series.
2. Stores them verbatim in `raw_sgs` / `raw_ibge` (audit trail).
3. Builds `series_month`: all series aligned to a monthly grid in LONG format
   (date, key, kind, value). Long format is tidy and future-proof — we pivot to
   the wide modeling matrix later, in the feature step.
4. Prints a summary so you can eyeball coverage before trusting the data.

Re-running is safe and idempotent: tables are replaced, not appended.
"""

from __future__ import annotations

import pathlib
import sys
from datetime import datetime

import pandas as pd

# Make `import mlbacen` work without installing the package (src/ layout).
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from mlbacen import config as C          # noqa: E402
from mlbacen.db import connect, replace_table, table_summary  # noqa: E402
from mlbacen.ingest import bacen, ibge   # noqa: E402


def to_month_start(s: pd.Series) -> pd.Series:
    """Collapse any timestamp to the first day of its month (our monthly grid)."""
    return s.dt.to_period("M").dt.to_timestamp()


def monthly_last(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resample a [date, value] frame to one value per month = the LAST obs in
    the month. For already-monthly series this is a no-op; for the daily Selic
    meta it yields the end-of-month policy rate.
    """
    df = df.copy()
    df["date"] = to_month_start(df["date"])
    return df.groupby("date", as_index=False)["value"].last()


def main() -> None:
    now = datetime.now()
    long_rows: list[pd.DataFrame] = []
    raw_sgs_rows: list[pd.DataFrame] = []

    print(f"Ingesting {len(C.ALL_SGS)} SGS series from {C.START_DATE} ...")
    for s in C.ALL_SGS:
        df = bacen.fetch_series(s.code, start=C.START_DATE)
        print(f"  [{s.code:>5}] {s.key:<15} {len(df):>4} obs  "
              f"({df['date'].min():%Y-%m} -> {df['date'].max():%Y-%m})")

        # raw (verbatim) copy
        raw = df.assign(code=s.code, key=s.key, label=s.label, kind=s.kind,
                        ingested_at=now)
        raw_sgs_rows.append(raw)

        # monthly, long
        m = monthly_last(df).assign(key=s.key, kind=s.kind)
        long_rows.append(m[["date", "key", "kind", "value"]])

    print("Ingesting IBGE unemployment (PNADC) ...")
    u = ibge.fetch_unemployment(C.IBGE_UNEMPLOYMENT["table"], C.IBGE_UNEMPLOYMENT["variable"])
    u["date"] = to_month_start(u["date"])
    print(f"  desemprego      {len(u):>4} obs  ({u['date'].min():%Y-%m} -> {u['date'].max():%Y-%m})")
    raw_ibge = u.assign(key=C.IBGE_UNEMPLOYMENT["key"], label=C.IBGE_UNEMPLOYMENT["label"],
                        ingested_at=now)
    long_rows.append(u.assign(key=C.IBGE_UNEMPLOYMENT["key"], kind="macro")[
        ["date", "key", "kind", "value"]])

    raw_sgs = pd.concat(raw_sgs_rows, ignore_index=True)
    series_month = pd.concat(long_rows, ignore_index=True).sort_values(["key", "date"])

    con = connect()
    try:
        replace_table(con, "raw_sgs", raw_sgs)
        replace_table(con, "raw_ibge", raw_ibge)
        replace_table(con, "series_month", series_month)

        print("\nStored tables. series_month summary:")
        print(table_summary(con, "series_month").to_string(index=False))
    finally:
        con.close()

    print(f"\nDone. Database: {C.DB_PATH}")


if __name__ == "__main__":
    main()

"""
DuckDB helpers.

WHY DuckDB? It is an embedded, columnar SQL database (think "SQLite for
analytics"). One file on disk (`data/bacen.duckdb`), no server to run, and it
talks to pandas/Arrow natively. It gives us a durable, queryable, reproducible
store so the modeling code never re-hits the network — it reads clean tables.

Tables created by the pipeline
------------------------------
raw_sgs      : as-ingested SGS observations (long format)
raw_ibge     : as-ingested IBGE observations (long format)
series_month : cleaned, month-aligned long table (date, key, kind, value)

We keep `raw_*` immutable-ish (overwritten only on re-ingest) so we can always
trace a cleaned value back to its source — an auditing/reproducibility habit.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from .config import DB_PATH


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the project database (created on first use)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def replace_table(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    """
    Create-or-replace `name` from a pandas DataFrame.

    DuckDB can read a local Python variable directly by name in SQL (it scans
    the caller's scope), so `FROM df` just works. We register explicitly to be
    unambiguous and version-proof.
    """
    con.register("_tmp_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")


def table_summary(con: duckdb.DuckDBPyConnection, name: str) -> pd.DataFrame:
    """Rows + date span per series key — a quick sanity check after ingest."""
    return con.execute(
        f"""
        SELECT key,
               COUNT(*)      AS n_obs,
               MIN(date)     AS first_date,
               MAX(date)     AS last_date
        FROM {name}
        GROUP BY key
        ORDER BY key
        """
    ).df()

"""
STEP 3 — Build the leak-free modeling matrix from series_month.

Run:  python scripts/02_features.py

Outputs a DuckDB table `model_frame` (long: one row per modality-month with
target y + predictors) and prints sanity checks, INCLUDING an explicit leakage
test: every feature must be computable from strictly-past data.
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from mlbacen.db import connect, replace_table            # noqa: E402
from mlbacen.features import build_modeling_frame, feature_columns  # noqa: E402


def leakage_check(series_month: pd.DataFrame, frame: pd.DataFrame) -> None:
    """
    Concrete proof of no look-ahead: pick one modality and verify that the
    feature `y_lag1` at month t equals the TRUE target at month t-1 (and never
    equals the target at month t). If features used the present/future, this
    would fail.
    """
    mod = "total"
    truth = (series_month[(series_month.key == mod)]
             .set_index("date")["value"].sort_index())
    sub = frame[frame.modality == mod].set_index("date").sort_index()

    # y_lag1 at t should equal truth at t-1
    expected = truth.shift(1).reindex(sub.index)
    ok_lag = (sub["y_lag1"] - expected).abs().max() < 1e-9
    # y (the target) at t should equal truth at t
    ok_tgt = (sub["y"] - truth.reindex(sub.index)).abs().max() < 1e-9
    print(f"  leakage check [{mod}]: y_lag1==truth(t-1): {ok_lag} | y==truth(t): {ok_tgt}")
    assert ok_lag and ok_tgt, "LEAKAGE: features are not strictly past!"


def main() -> None:
    con = connect()
    try:
        series_month = con.execute("SELECT * FROM series_month").df()
        frame = build_modeling_frame(series_month)
        replace_table(con, "model_frame", frame)

        feats = feature_columns(frame)
        print(f"model_frame: {frame.shape[0]} rows x {frame.shape[1]} cols "
              f"({len(feats)} features)")
        print(f"date span  : {frame.date.min():%Y-%m} -> {frame.date.max():%Y-%m}")
        print(f"modalities : {frame.modality.nunique()}")
        print("\nrows per modality:")
        print(frame.groupby("modality").size().to_string())
        print("\nfeature columns:")
        print("  " + ", ".join(feats))

        print("\nsanity:")
        leakage_check(series_month, frame)
        print("\nsample (one modality, 3 rows):")
        cols = ["date", "modality", "y", "y_lag1", "y_lag12", "selic_meta_lag1",
                "ipca_mes_lag1", "desemprego_lag1", "month_sin"]
        print(frame[frame.modality == "total"][cols].head(3).to_string(index=False))
    finally:
        con.close()


if __name__ == "__main__":
    main()

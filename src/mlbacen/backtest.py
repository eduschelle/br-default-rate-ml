"""
Temporal backtesting — expanding-window, one-step-ahead.

Why not a random train/test split? Because time has an arrow. A random split
lets the model train on 2024 to predict 2019 — impossible in reality, and it
inflates the score. The only honest evaluation walks forward through time.

EXPANDING WINDOW
    origin #1: train on months [0 .. k],     test month k+1
    origin #2: train on months [0 .. k+1],   test month k+2
    ...
Each model is REFIT at every origin on all data available up to that point,
then predicts exactly the next month. We never, at any origin, touch a month
at or after the test month. Collecting all those one-step predictions gives a
realistic out-of-sample track record.

Each test row already carries `y_lag1` (last month's rate = `y_prev`) and
`y_lag12` (the seasonal-naive forecast `y_naive`), so downstream metrics
(directional accuracy, MASE) need no extra bookkeeping.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def expanding_origins(frame: pd.DataFrame, min_train_months: int, step: int = 1):
    """Yield (test_date, train_df, test_df) walking forward in time."""
    dates = np.sort(frame["date"].unique())
    for i in range(min_train_months, len(dates), step):
        test_date = dates[i]
        train = frame[frame["date"] < test_date]
        test = frame[frame["date"] == test_date]
        if len(test) == 0:
            continue
        yield test_date, train, test


def run_backtest(frame: pd.DataFrame, feat_cols: list[str], modalities: list[str],
                 models: list, min_train_months: int = 60, step: int = 1,
                 verbose: bool = True) -> pd.DataFrame:
    """
    Run every model through the expanding-window backtest.

    Returns a tidy long frame:
        [date, modality, model, y, y_pred, y_prev, y_naive]
    """
    records: list[pd.DataFrame] = []
    origins = list(expanding_origins(frame, min_train_months, step))
    if verbose:
        first = pd.Timestamp(origins[0][0]).strftime("%Y-%m")
        last = pd.Timestamp(origins[-1][0]).strftime("%Y-%m")
        print(f"Backtest: {len(origins)} origins, {first} -> {last}, "
              f"{len(models)} models")

    for n, (test_date, train, test) in enumerate(origins, 1):
        base = test[["date", "modality", "y", "y_lag1", "y_lag12"]].rename(
            columns={"y_lag1": "y_prev", "y_lag12": "y_naive"})
        for m in models:
            m.fit(train, feat_cols, modalities)
            preds = np.asarray(m.predict(test, feat_cols, modalities), dtype=float)
            rec = base.copy()
            rec["model"] = m.name
            rec["y_pred"] = preds
            records.append(rec)
        if verbose and (n % 20 == 0 or n == len(origins)):
            td = pd.Timestamp(test_date).strftime("%Y-%m")
            print(f"  origin {n}/{len(origins)} ({td}) done")

    return pd.concat(records, ignore_index=True)

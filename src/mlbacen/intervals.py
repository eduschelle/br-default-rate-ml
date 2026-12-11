"""
Prediction intervals via time-series split-conformal.

A point forecast ("default rate = 4.7%") is a lie of omission — it hides how
UNCERTAIN we are. A prediction interval ("80% chance it lands in 4.3%–5.1%")
is the honest object a risk committee can act on.

Method (conformal, leak-free)
------------------------------
For each (model, modality), walk forward in time. To build the interval for
month t, look ONLY at the model's residuals  r_s = y_s - yhat_s  on PAST months
s < t, take their empirical 10th and 90th percentiles, and shift the point
forecast by them:

    lower_t = yhat_t + quantile(past residuals, 0.10)
    upper_t = yhat_t + quantile(past residuals, 0.90)

That nominally targets 80% coverage. Because it uses only past residuals it
never peeks ahead, so the coverage we measure on month t is trustworthy.
Using SIGNED residual quantiles (not symmetric ±) lets the interval lean the
right way if the model is biased. We require a warm-up of `min_hist` past
residuals before emitting any interval.

Two numbers judge an interval (and they trade off):
  * COVERAGE  — share of truths that land inside. Should be ~0.80. Too low =
                over-confident; too high = uninformatively wide.
  * SHARPNESS — mean width. Narrower is better AT EQUAL coverage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def conformal_intervals(preds: pd.DataFrame, lo_q: float = 0.10,
                        hi_q: float = 0.90, min_hist: int = 12) -> pd.DataFrame:
    """
    Add `lo`/`hi` columns to the backtest predictions. Input needs columns
    [date, modality, model, y, y_pred, y_prev, y_naive]. Rows without enough
    residual history to form an interval are dropped.
    """
    out: list[pd.DataFrame] = []
    for (_model, _mod), g in preds.groupby(["model", "modality"], sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        resid = (g["y"] - g["y_pred"]).to_numpy(dtype=float)
        lo = np.full(len(g), np.nan)
        hi = np.full(len(g), np.nan)
        for i in range(min_hist, len(g)):
            past = resid[:i]                      # strictly past residuals
            lo[i] = g["y_pred"].iloc[i] + np.quantile(past, lo_q)
            hi[i] = g["y_pred"].iloc[i] + np.quantile(past, hi_q)
        g = g.assign(lo=lo, hi=hi)
        out.append(g)

    res = pd.concat(out, ignore_index=True)
    return res.dropna(subset=["lo", "hi"]).reset_index(drop=True)

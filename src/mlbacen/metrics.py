"""
Metrics — statistical AND business, kept distinct on purpose.

A model can win on statistical error yet be useless for a decision, and vice
versa. We always report both.

Statistical (how close are the numbers?)
  * MAE   — mean absolute error, same unit as the rate (percentage points).
  * RMSE  — penalizes big misses more; also in p.p.
  * MASE  — MAE divided by the MAE of a seasonal-naive forecast (last year's
            same month). MASE < 1 means "better than the naive benchmark".
            Scale-free, so it's comparable across modalities with very
            different default levels.

Business (does it support the decision?)
  * directional_accuracy — of the sign of the month-over-month CHANGE, how
            often did we get the direction right? A risk desk cares whether
            delinquency is turning up, not the third decimal.
  * alert_f1 — treat "rate rose by >= `thr` p.p. vs last month" as an ALERT
            event; measure precision/recall/F1 of predicted alerts. This turns
            a regression into the yes/no decision a credit team actually makes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mase(y_true, y_pred, y_naive) -> float:
    """
    MASE = MAE(model) / MAE(seasonal-naive). `y_naive` is the naive prediction
    (e.g. value 12 months earlier) aligned to y_true. Robust to zero via guard.
    """
    denom = mae(y_true, y_naive)
    if denom == 0 or np.isnan(denom):
        return float("nan")
    return mae(y_true, y_pred) / denom


def directional_accuracy(y_true, y_pred, y_prev) -> float:
    """
    Fraction of months where the predicted direction of change (vs last
    observed value `y_prev`) matches the actual direction. Flat (0) counts as
    a correct call only if both are flat.
    """
    yt, yp, y0 = map(np.asarray, (y_true, y_pred, y_prev))
    true_dir = np.sign(yt - y0)
    pred_dir = np.sign(yp - y0)
    return float(np.mean(true_dir == pred_dir))


def alert_metrics(y_true, y_pred, y_prev, thr: float = 0.2) -> dict:
    """
    Define an ALERT = default rate rose by >= `thr` p.p. vs last month.
    Compare predicted alerts to actual alerts -> precision / recall / F1.
    """
    yt, yp, y0 = map(np.asarray, (y_true, y_pred, y_prev))
    actual = (yt - y0) >= thr
    predicted = (yp - y0) >= thr

    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))

    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    if precision and recall and not np.isnan(precision) and not np.isnan(recall) and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = float("nan")
    return {"alert_precision": precision, "alert_recall": recall, "alert_f1": f1,
            "n_alerts_actual": int(actual.sum())}


def interval_coverage(y_true, lower, upper) -> dict:
    """
    For prediction intervals: empirical COVERAGE (share of truths inside the
    interval — should match the nominal level, e.g. 0.80) and mean WIDTH
    (sharpness; narrower is better at equal coverage).
    """
    yt, lo, hi = map(np.asarray, (y_true, lower, upper))
    covered = (yt >= lo) & (yt <= hi)
    return {"coverage": float(np.mean(covered)), "mean_width": float(np.mean(hi - lo))}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a long results frame with columns
    [modality, y, y_pred, y_prev, y_naive], compute per-modality + overall
    statistical & business metrics.
    """
    def _one(g: pd.DataFrame) -> pd.Series:
        out = {
            "n": len(g),
            "MAE": mae(g.y, g.y_pred),
            "RMSE": rmse(g.y, g.y_pred),
            "MASE": mase(g.y, g.y_pred, g.y_naive),
            "dir_acc": directional_accuracy(g.y, g.y_pred, g.y_prev),
        }
        out.update(alert_metrics(g.y, g.y_pred, g.y_prev))
        return pd.Series(out)

    per_mod = df.groupby("modality").apply(_one, include_groups=False)
    overall = _one(df).rename("ALL")
    return pd.concat([per_mod, overall.to_frame().T])

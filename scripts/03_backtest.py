"""
STEPS 4 & 5 — Expanding-window backtest of all models; compare them.

Run:  python scripts/03_backtest.py

Fits 4 predictors at every monthly origin (naive, linear, xgboost, mlp),
collects one-step-ahead forecasts, stores them in DuckDB (`backtest_preds`),
and prints a head-to-head comparison with statistical AND business metrics.

Read the numbers like this:
  * MASE < 1  -> beats the seasonal-naive floor (the point of modeling).
  * Lower MAE/RMSE is better (percentage points).
  * dir_acc   -> did we call the direction of change right (business signal)?
  * alert_f1  -> quality of "delinquency is spiking" alerts (the real decision).
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from mlbacen import metrics                                  # noqa: E402
from mlbacen.backtest import run_backtest                    # noqa: E402
from mlbacen.db import connect, replace_table                # noqa: E402
from mlbacen.features import feature_columns                 # noqa: E402
from mlbacen.models.baseline import LinearModel, SeasonalNaive  # noqa: E402
from mlbacen.models.gboost import GBoostModel                # noqa: E402
from mlbacen.models.torch_mlp import DEVICE, TorchMLP        # noqa: E402

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def main() -> None:
    con = connect()
    try:
        frame = con.execute("SELECT * FROM model_frame ORDER BY modality, date").df()
        frame["date"] = pd.to_datetime(frame["date"])
    finally:
        con.close()

    feat_cols = feature_columns(frame)
    modalities = sorted(frame["modality"].unique())
    print(f"model_frame: {frame.shape[0]} rows, {len(feat_cols)} features, "
          f"{len(modalities)} modalities | MLP device: {DEVICE}\n")

    models = [SeasonalNaive(), LinearModel(), GBoostModel(), TorchMLP()]

    # 5 years of monthly history before the first forecast.
    results = run_backtest(frame, feat_cols, modalities, models,
                           min_train_months=60, step=1)

    # Persist raw predictions for later steps (intervals, SHAP, reports).
    con = connect()
    try:
        replace_table(con, "backtest_preds", results)
    finally:
        con.close()

    # ---- Head-to-head overall comparison ----
    print("\n================ OVERALL (all modalities pooled) ================")
    rows = []
    for name, g in results.groupby("model"):
        rows.append(pd.Series({
            "MAE": metrics.mae(g.y, g.y_pred),
            "RMSE": metrics.rmse(g.y, g.y_pred),
            "MASE": metrics.mase(g.y, g.y_pred, g.y_naive),
            "dir_acc": metrics.directional_accuracy(g.y, g.y_pred, g.y_prev),
            **{k: v for k, v in metrics.alert_metrics(g.y, g.y_pred, g.y_prev).items()
               if k in ("alert_precision", "alert_recall", "alert_f1")},
        }, name=name))
    comp = pd.DataFrame(rows).sort_values("MAE")
    print(comp.round(3).to_string())

    # ---- Per-modality MAE, best model vs naive ----
    best = comp.index[0]
    print(f"\n============ Per-modality MAE: {best} vs naive_seasonal ============")
    piv = (results[results.model.isin([best, "naive_seasonal"])]
           .assign(abserr=lambda d: (d.y - d.y_pred).abs())
           .pivot_table(index="modality", columns="model", values="abserr", aggfunc="mean"))
    piv["improvement_%"] = (1 - piv[best] / piv["naive_seasonal"]) * 100
    print(piv.round(3).sort_values("improvement_%", ascending=False).to_string())

    print(f"\nStored per-row predictions in table `backtest_preds` "
          f"({len(results)} rows). Best overall by MAE: {best}.")


if __name__ == "__main__":
    main()

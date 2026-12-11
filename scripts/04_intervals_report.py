"""
STEP 6 — Prediction intervals + per-modality error report.

Run:  python scripts/04_intervals_report.py

Reads `backtest_preds`, then:
  1. Builds 80% conformal prediction intervals (leak-free) -> table
     `backtest_intervals`.
  2. Reports COVERAGE vs SHARPNESS per model (is an "80%" interval really 80%?).
  3. Writes a per-(model, modality) error table to reports/error_report.csv.
  4. Renders three figures into reports/figures/:
       - coverage_by_model.png     (reliability of the intervals)
       - mae_by_modality.png       (where the error lives)
       - forecasts_xgboost.png     (actual vs predicted + 80% band, per modality)
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")  # headless: render straight to PNG, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from mlbacen import config as C, metrics                 # noqa: E402
from mlbacen.db import connect, replace_table            # noqa: E402
from mlbacen.intervals import conformal_intervals        # noqa: E402
from mlbacen.plotting import (MODEL_COLORS, MUTED, INK, apply_style)  # noqa: E402

REAL_MODELS = ["xgboost", "mlp", "linear"]
NOMINAL = 0.80


def per_modality_table(preds: pd.DataFrame, ivals: pd.DataFrame) -> pd.DataFrame:
    """Point metrics (all rows) + interval metrics (interval rows), per model x modality."""
    rows = []
    for (model, mod), g in preds.groupby(["model", "modality"], sort=False):
        rec = {
            "model": model, "modality": mod,
            "MAE": metrics.mae(g.y, g.y_pred),
            "RMSE": metrics.rmse(g.y, g.y_pred),
            "MASE": metrics.mase(g.y, g.y_pred, g.y_naive),
            "dir_acc": metrics.directional_accuracy(g.y, g.y_pred, g.y_prev),
            "alert_f1": metrics.alert_metrics(g.y, g.y_pred, g.y_prev)["alert_f1"],
        }
        gi = ivals[(ivals.model == model) & (ivals.modality == mod)]
        cov = metrics.interval_coverage(gi.y, gi.lo, gi.hi) if len(gi) else {"coverage": np.nan, "mean_width": np.nan}
        rec["coverage"] = cov["coverage"]
        rec["interval_width"] = cov["mean_width"]
        rows.append(rec)
    return pd.DataFrame(rows)


def fig_coverage(ivals: pd.DataFrame, path: pathlib.Path) -> None:
    models = REAL_MODELS + ["naive_seasonal"]
    covs = [metrics.interval_coverage(
        ivals[ivals.model == m].y, ivals[ivals.model == m].lo,
        ivals[ivals.model == m].hi)["coverage"] for m in models]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(models, covs, color=[MODEL_COLORS[m] for m in models], width=0.6)
    ax.axhline(NOMINAL, color=INK, lw=1.5, ls="--")
    ax.text(len(models) - 0.5, NOMINAL + 0.01, "nominal 80%", ha="right", color=INK, fontsize=9)
    for b, c in zip(bars, covs):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.01, f"{c:.0%}", ha="center", fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("empirical coverage")
    ax.set_title("Interval reliability: do 80% intervals contain the truth 80% of the time?")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_mae_by_modality(table: pd.DataFrame, path: pathlib.Path) -> None:
    models = ["xgboost", "mlp", "linear", "naive_seasonal"]
    piv = table.pivot(index="modality", columns="model", values="MAE")
    piv = piv.sort_values("xgboost")
    mods = list(piv.index)
    y = np.arange(len(mods)); h = 0.2

    fig, ax = plt.subplots(figsize=(9, 6))
    for i, m in enumerate(models):
        ax.barh(y + (1.5 - i) * h, piv[m].values, height=h,
                color=MODEL_COLORS[m], label=m)
    ax.set_yticks(y); ax.set_yticklabels(mods)
    ax.set_xlabel("MAE (percentage points) — lower is better")
    ax.set_title("Per-modality error by model (sorted by XGBoost)")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_forecasts(ivals: pd.DataFrame, model: str, path: pathlib.Path) -> None:
    g_all = ivals[ivals.model == model]
    mods = sorted(g_all.modality.unique())
    color = MODEL_COLORS[model]
    fig, axes = plt.subplots(5, 2, figsize=(13, 15), sharex=True)
    for ax, mod in zip(axes.ravel(), mods):
        g = g_all[g_all.modality == mod].sort_values("date")
        ax.fill_between(g.date, g.lo, g.hi, color=color, alpha=0.18, lw=0,
                        label="80% interval")
        ax.plot(g.date, g.y_pred, color=color, lw=1.6, label="predicted")
        ax.plot(g.date, g.y, color=INK, lw=1.2, label="actual")
        ax.set_title(mod, fontsize=10, loc="left")
    axes.ravel()[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle(f"{model}: actual vs predicted default rate with 80% intervals", y=0.995)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main() -> None:
    apply_style()
    con = connect()
    try:
        preds = con.execute("SELECT * FROM backtest_preds").df()
        preds["date"] = pd.to_datetime(preds["date"])
    finally:
        con.close()

    ivals = conformal_intervals(preds, lo_q=0.10, hi_q=0.90, min_hist=12)

    con = connect()
    try:
        replace_table(con, "backtest_intervals", ivals)
    finally:
        con.close()

    # ---- coverage vs sharpness (overall) ----
    print("============ Interval reliability (nominal 80%) ============")
    print(f"{'model':<16}{'coverage':>10}{'mean_width':>12}")
    for m in REAL_MODELS + ["naive_seasonal"]:
        gi = ivals[ivals.model == m]
        c = metrics.interval_coverage(gi.y, gi.lo, gi.hi)
        print(f"{m:<16}{c['coverage']:>10.1%}{c['mean_width']:>12.3f}")

    # ---- per-modality error report ----
    table = per_modality_table(preds, ivals)
    out_csv = C.REPORTS / "error_report.csv"
    table.sort_values(["model", "modality"]).to_csv(out_csv, index=False)
    print(f"\nWrote per-(model,modality) metrics to {out_csv}")

    print("\n===== XGBoost per-modality (sorted hardest first by MAE) =====")
    xg = table[table.model == "xgboost"].sort_values("MAE", ascending=False)
    print(xg[["modality", "MAE", "MASE", "dir_acc", "alert_f1", "coverage", "interval_width"]]
          .round(3).to_string(index=False))

    # ---- figures ----
    apply_style()
    fig_coverage(ivals, C.FIGURES / "coverage_by_model.png")
    fig_mae_by_modality(table, C.FIGURES / "mae_by_modality.png")
    fig_forecasts(ivals, "xgboost", C.FIGURES / "forecasts_xgboost.png")
    print(f"\nSaved 3 figures to {C.FIGURES}")


if __name__ == "__main__":
    main()

"""
AD-HOC — "which method was most accurate on the newly published month(s)?"

Reruns the expanding-window backtest with the non-Torch models (seasonal-naive,
linear, XGBoost) — the PyTorch MLP is temporarily blocked by a Windows
Application Control policy (WinError 4551 on torch's shm.dll) — then zooms in on
the latest origins: each model forecast the new month one step ahead, trained
ONLY on prior data, so comparing its forecast to the freshly published actual is
an honest out-of-sample test.

Prints, for the new month(s):
  * actual vs each model's forecast, per modality, with absolute error
  * which model won per modality
  * overall ranking (mean absolute error) on the new month(s)
Plus the full-period ranking for context.

Run:  python scripts/06_new_month_eval.py
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from mlbacen import metrics                                      # noqa: E402
from mlbacen.backtest import run_backtest                        # noqa: E402
from mlbacen.db import connect, replace_table                    # noqa: E402
from mlbacen.features import feature_columns                     # noqa: E402
from mlbacen.models.baseline import LinearModel, SeasonalNaive   # noqa: E402
from mlbacen.models.gboost import GBoostModel                    # noqa: E402

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)

# How many of the most recent origins to treat as "new".
N_NEW = 2


def main() -> None:
    con = connect()
    try:
        frame = con.execute("SELECT * FROM model_frame ORDER BY modality, date").df()
        frame["date"] = pd.to_datetime(frame["date"])
    finally:
        con.close()

    feat_cols = feature_columns(frame)
    modalities = sorted(frame["modality"].unique())

    models = [SeasonalNaive(), LinearModel(), GBoostModel()]
    results = run_backtest(frame, feat_cols, modalities, models,
                           min_train_months=60, step=1, verbose=True)
    results["date"] = pd.to_datetime(results["date"])

    # Persist (3-model table; does NOT overwrite the 4-model backtest_preds).
    con = connect()
    try:
        replace_table(con, "backtest_preds_nomlp", results)
    finally:
        con.close()

    new_dates = sorted(results["date"].unique())[-N_NEW:]
    lab = ", ".join(pd.Timestamp(d).strftime("%Y-%m") for d in new_dates)
    new = results[results["date"].isin(new_dates)].copy()
    new["abs_err"] = (new["y"] - new["y_pred"]).abs()

    print("\n" + "=" * 70)
    print(f"NEW MONTH(S) UNDER TEST: {lab}")
    print("=" * 70)

    # Per (modality, date): actual + each model's forecast + abs error
    for d in new_dates:
        dd = pd.Timestamp(d).strftime("%Y-%m")
        sub = new[new["date"] == d]
        wide = sub.pivot_table(index="modality", columns="model",
                               values="y_pred", aggfunc="first")
        wide.insert(0, "ACTUAL", sub.groupby("modality")["y"].first())
        err = sub.pivot_table(index="modality", columns="model",
                              values="abs_err", aggfunc="first")
        err.columns = [f"|err| {c}" for c in err.columns]
        out = wide.join(err)
        out["winner"] = err.idxmin(axis=1).str.replace("|err| ", "", regex=False)
        print(f"\n--- {dd}  (forecast vs actual, percentage points) ---")
        print(out.round(3).to_string())

    # Overall ranking on the new month(s)
    print(f"\n============ OVERALL on new month(s) [{lab}] ============")
    rank = (new.groupby("model")
               .apply(lambda g: pd.Series({
                   "MAE": metrics.mae(g.y, g.y_pred),
                   "RMSE": metrics.rmse(g.y, g.y_pred),
                   "MASE": metrics.mase(g.y, g.y_pred, g.y_naive),
                   "dir_acc": metrics.directional_accuracy(g.y, g.y_pred, g.y_prev),
               }), include_groups=False)
               .sort_values("MAE"))
    print(rank.round(4).to_string())
    print(f"\n>>> MOST ACCURATE on the new month(s): {rank.index[0]} "
          f"(lowest MAE = {rank['MAE'].iloc[0]:.4f} p.p.)")

    # Full-period ranking for context
    print("\n============ Full-period ranking (all origins, context) ============")
    full = (results.groupby("model")
                   .apply(lambda g: pd.Series({
                       "MAE": metrics.mae(g.y, g.y_pred),
                       "MASE": metrics.mase(g.y, g.y_pred, g.y_naive),
                   }), include_groups=False)
                   .sort_values("MAE"))
    print(full.round(4).to_string())


if __name__ == "__main__":
    main()

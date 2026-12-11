"""
STEP 7 — SHAP explanations for the XGBoost model.

Run:  python scripts/05_shap.py

Backtesting tells us HOW WELL the model predicts; SHAP tells us WHY. It
decomposes every prediction into additive, signed contributions per feature
(in percentage points), so "the forecast is 6.2%" becomes "baseline 5.1%,
+0.8 because last month was high, +0.3 because unemployment rose, ...".

We fit ONE XGBoost on the full history (same hyper-params as the backtest) and
explain it with shap.TreeExplainer (exact for trees). Outputs:
  * shap_global_importance.png   - mean |contribution| per feature (what matters)
  * shap_beeswarm.png            - same, but showing DIRECTION (high/low -> up/down)
  * shap_importance_by_modality.png - which drivers matter for which modality
  * shap_waterfall_example.png   - one prediction fully explained
  * reports/shap_global_importance.csv

Caveat: SHAP explains THIS MODEL's logic (association), not economic causation.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from mlbacen import config as C                       # noqa: E402
from mlbacen.db import connect                         # noqa: E402
from mlbacen.features import feature_columns           # noqa: E402
from mlbacen.models.common import build_design         # noqa: E402
from mlbacen.models.gboost import GBoostModel          # noqa: E402
from mlbacen.plotting import SERIES, INK, apply_style  # noqa: E402

# Blue sequential ramp (one hue, light->dark) for the magnitude heatmap.
BLUE_SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#eef5fd", "#9ec5f4", "#3987e5", "#256abf", "#0d366b"])


def main() -> None:
    apply_style()
    con = connect()
    try:
        frame = con.execute("SELECT * FROM model_frame ORDER BY modality, date").df()
        frame["date"] = pd.to_datetime(frame["date"])
    finally:
        con.close()

    feat_cols = feature_columns(frame)
    modalities = sorted(frame["modality"].unique())

    # Design matrix with readable names; wrap as DataFrame so SHAP shows names.
    X, y, n_num, names = build_design(frame, feat_cols, modalities)
    Xdf = pd.DataFrame(X, columns=names)

    # Fit the SAME XGBoost used in the backtest, on all history.
    gb = GBoostModel()
    gb.model.fit(Xdf, y)
    print(f"Fitted XGBoost on {len(Xdf)} rows, {Xdf.shape[1]} features.")

    explainer = shap.TreeExplainer(gb.model)
    expl = explainer(Xdf)                 # Explanation object (values + data + names)
    sv = expl.values                      # (n_samples, n_features), units = p.p.

    # ---- Global importance (mean |SHAP|) ----
    imp = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
    imp.to_csv(C.REPORTS / "shap_global_importance.csv", header=["mean_abs_shap"])
    print("\nTop 12 features by mean |SHAP| (percentage points):")
    print(imp.head(12).round(4).to_string())

    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color=SERIES[0])
    ax.set_xlabel("mean |SHAP| (p.p.) — average impact on the forecast")
    ax.set_title("Global feature importance (XGBoost)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "shap_global_importance.png"); plt.close(fig)

    # ---- Beeswarm (importance WITH direction) ----
    plt.figure()
    shap.summary_plot(sv, Xdf, max_display=15, show=False)
    plt.title("SHAP beeswarm: feature value (color) vs impact (x)", fontsize=11)
    plt.tight_layout(); plt.savefig(C.FIGURES / "shap_beeswarm.png"); plt.close()

    # ---- Per-modality driver heatmap (numeric features only) ----
    num_names = names[:n_num]
    # top numeric drivers globally, for a readable heatmap
    top_num = imp[num_names].head(10).index.tolist()
    mat = np.zeros((len(modalities), len(top_num)))
    for i, m in enumerate(modalities):
        rows = (frame["modality"] == m).to_numpy()
        for j, f in enumerate(top_num):
            k = names.index(f)
            mat[i, j] = np.abs(sv[rows, k]).mean()

    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(mat, cmap=BLUE_SEQ, aspect="auto")
    ax.set_xticks(range(len(top_num))); ax.set_xticklabels(top_num, rotation=40, ha="right")
    ax.set_yticks(range(len(modalities))); ax.set_yticklabels(modalities)
    cbar = fig.colorbar(im, ax=ax); cbar.set_label("mean |SHAP| (p.p.)")
    ax.set_title("Which drivers matter for which modality (XGBoost)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "shap_importance_by_modality.png"); plt.close(fig)

    # ---- Local explanation: one high-prediction month for a volatile modality ----
    mask = (frame["modality"] == "pf_cheque_esp").to_numpy()
    pred = gb.model.predict(Xdf)
    cand = np.where(mask)[0]
    idx = cand[np.argmax(pred[cand])]     # the month it predicted the highest rate
    when = frame["date"].iloc[idx].strftime("%Y-%m")
    plt.figure()
    shap.plots.waterfall(expl[idx], max_display=12, show=False)
    plt.title(f"Why XGBoost predicted a high rate: pf_cheque_esp {when}", fontsize=10)
    plt.tight_layout(); plt.savefig(C.FIGURES / "shap_waterfall_example.png"); plt.close()

    print(f"\nSaved 4 SHAP figures to {C.FIGURES}")
    print(f"Local example explained: pf_cheque_esp {when} "
          f"(predicted {pred[idx]:.2f}%, actual {y[idx]:.2f}%)")


if __name__ == "__main__":
    main()

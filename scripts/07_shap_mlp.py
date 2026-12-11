"""
STEP 7b — SHAP explanations for the PyTorch MLP (the neural-net counterpart of
scripts/05_shap.py, which did XGBoost).

Why a different explainer?
--------------------------
SHAP's TreeExplainer is EXACT but tree-only. A neural net needs a different
method. We use KernelExplainer — model-agnostic: it treats the model as a black
box and estimates each feature's contribution by repeatedly asking "how does the
prediction change when I swap this feature for a 'typical' (background) value?"
It approximates the same Shapley values TreeExplainer computes exactly, just
slower, so we explain a representative SAMPLE, not all 1730 rows.

What we explain
---------------
We wrap the MLP's FULL prediction pipeline so the attributions are in the same
percentage-point units as the XGBoost plot and directly comparable:

    f(x) = net( standardize(x) )  +  x[y_lag1]      # residual model: add baseline

Because the "+ y_lag1" baseline is INSIDE the wrapper, KernelExplainer correctly
credits y_lag1 with its full effect (both as a network input and as the
random-walk baseline) — exactly like the tree explanation does for the level.

Outputs (mirror the XGBoost ones, with _mlp suffix):
  * reports/shap_mlp_global_importance.csv
  * shap_mlp_global_importance.png   - mean |contribution| per feature
  * shap_mlp_beeswarm.png            - importance WITH direction
  * shap_mlp_waterfall_example.png   - one prediction fully explained
Run (must be the WSL GPU venv):  python scripts/07_shap_mlp.py
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt       # noqa: E402
import numpy as np                    # noqa: E402
import pandas as pd                   # noqa: E402
import shap                           # noqa: E402
import torch                          # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from mlbacen import config as C                       # noqa: E402
from mlbacen.db import connect                         # noqa: E402
from mlbacen.features import feature_columns           # noqa: E402
from mlbacen.models.common import build_design         # noqa: E402
from mlbacen.models.torch_mlp import DEVICE, TorchMLP  # noqa: E402
from mlbacen.plotting import SERIES, apply_style       # noqa: E402

# How many rows to explain (KernelExplainer is slow) and background size.
N_PER_MODALITY = 12          # stratified sample for global view
N_BACKGROUND = 30            # "typical" reference rows
EXAMPLE_MODALITY = "pf_cheque_esp"
EXAMPLE_DATE = "2016-01-01"  # same row as the XGBoost waterfall, for comparison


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

    # Full design matrix + readable names (numeric feats first, then mod dummies).
    X, y, n_num, names = build_design(frame, feat_cols, modalities)
    idx_ylag1 = names.index("y_lag1")

    # Fit the SAME MLP used in the backtest, on all history (like 05_shap did GB).
    mlp = TorchMLP()
    mlp.fit(frame, feat_cols, modalities)
    print(f"Fitted MLP on {len(X)} rows, {X.shape[1]} inputs | device={DEVICE}")

    # ---- Wrapper: reproduce MLP.predict() from a raw design matrix ----
    def f(Xmat: np.ndarray) -> np.ndarray:
        Xmat = np.asarray(Xmat, dtype=float)
        Xs = mlp.scaler.transform(Xmat)
        mlp.net.eval()
        with torch.no_grad():
            resid = mlp.net(torch.tensor(Xs, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        return resid + Xmat[:, idx_ylag1]      # add the random-walk baseline back

    # ---- Background summary (what "typical" means) ----
    bg = shap.kmeans(X, N_BACKGROUND)
    explainer = shap.KernelExplainer(f, bg)
    base = float(np.ravel(explainer.expected_value)[0])
    print(f"Baseline E[f(X)] over background = {base:.3f} p.p.")

    # ---- Stratified sample to explain (so every modality is represented) ----
    rng = np.random.default_rng(42)
    rows = []
    for m in modalities:
        pool = np.where(frame["modality"].to_numpy() == m)[0]
        take = rng.choice(pool, size=min(N_PER_MODALITY, len(pool)), replace=False)
        rows.extend(take.tolist())
    rows = np.array(sorted(rows))
    Xs_explain = X[rows]

    print(f"Explaining {len(rows)} rows with KernelExplainer (this is the slow part)...")
    sv = explainer.shap_values(Xs_explain, l1_reg=f"num_features({len(names)})")
    sv = np.array(sv[0] if isinstance(sv, list) else sv)   # (n_rows, n_features)

    Xdf = pd.DataFrame(Xs_explain, columns=names)

    # ---- Global importance (mean |SHAP|) ----
    imp = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
    imp.to_csv(C.REPORTS / "shap_mlp_global_importance.csv", header=["mean_abs_shap"])
    print("\nTop 12 features by mean |SHAP| (MLP, percentage points):")
    print(imp.head(12).round(4).to_string())

    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values, color=SERIES[1])   # orange = MLP's model color
    ax.set_xlabel("mean |SHAP| (p.p.) — average impact on the forecast")
    ax.set_title("Global feature importance (PyTorch MLP)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "shap_mlp_global_importance.png"); plt.close(fig)

    # ---- Beeswarm (importance WITH direction) ----
    plt.figure()
    shap.summary_plot(sv, Xdf, max_display=15, show=False)
    plt.title("SHAP beeswarm (MLP): feature value (color) vs impact (x)", fontsize=11)
    plt.tight_layout(); plt.savefig(C.FIGURES / "shap_mlp_beeswarm.png"); plt.close()

    # ---- Local waterfall: the same row the XGBoost plot used ----
    sel = np.where((frame["modality"] == EXAMPLE_MODALITY).to_numpy()
                   & (frame["date"] == pd.Timestamp(EXAMPLE_DATE)).to_numpy())[0]
    if len(sel) == 0:                 # fallback: highest-predicted month
        mask = (frame["modality"] == EXAMPLE_MODALITY).to_numpy()
        cand = np.where(mask)[0]
        sel = [cand[int(np.argmax(f(X[cand])))]]
    i = int(sel[0])
    when = frame["date"].iloc[i].strftime("%Y-%m")

    sv_one = explainer.shap_values(X[i:i + 1], l1_reg=f"num_features({len(names)})")
    sv_one = np.array(sv_one[0] if isinstance(sv_one, list) else sv_one).ravel()
    expl = shap.Explanation(values=sv_one, base_values=base,
                            data=X[i], feature_names=names)
    plt.figure()
    shap.plots.waterfall(expl, max_display=12, show=False)
    plt.title(f"Why the MLP predicted this rate: {EXAMPLE_MODALITY} {when}", fontsize=10)
    plt.tight_layout(); plt.savefig(C.FIGURES / "shap_mlp_waterfall_example.png"); plt.close()

    pred = float(f(X[i:i + 1])[0])
    print(f"\nLocal example: {EXAMPLE_MODALITY} {when} "
          f"(MLP predicted {pred:.2f}%, actual {y[i]:.2f}%)")
    print(f"Saved 3 MLP SHAP figures to {C.FIGURES}")


if __name__ == "__main__":
    main()

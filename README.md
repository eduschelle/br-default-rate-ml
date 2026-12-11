# br-default-rate-ml — Forecasting Brazilian credit default rates

A **hands-on ML learning project**: predict the monthly credit **default rate**
(*taxa de inadimplência*) per credit modality from public Brazilian data
(**BACEN SGS + IBGE**), comparing three modeling approaches with the full rigor
of real time-series ML — temporal validation, no leakage, prediction intervals,
per-modality error analysis, and SHAP explanations.

It doubles as a hands-on **PyTorch** tutorial (tensors, autograd, training
loops, optimizers, regularization, GPU).

## Headline results

A 4-model, expanding-window backtest (2017–2026, one-month-ahead, 10 modalities):

| Model | MAE (p.p.) | MASE vs naive |
|---|---:|---:|
| XGBoost | 0.307 | 0.245 |
| Neural net (PyTorch MLP) | 0.317 | 0.252 |
| Linear | 0.355 | 0.283 |
| Seasonal-naive (baseline) | 1.257 | 1.000 |

- **XGBoost and the neural net finish in a statistical tie**, all three models
  ~4× more accurate than a naive "same month last year" forecast.
- **SHAP shows the forecast runs on momentum** — last month's rate dominates;
  macro drivers (Selic, inflation, unemployment) barely move the 1-month horizon.
- **Trees can't extrapolate**: when default pushes to record highs (2026),
  XGBoost under-shoots while the linear model and the MLP ride the trend — so on
  the freshest out-of-sample month the two *simplest* models won.
- The PyTorch MLP only became competitive after a **residual connection**
  (predict the *change* from last month, then add it back).

### Error by credit modality

Every model crushes the naive baseline, but the error concentrates in the
volatile, high-rate overdraft lines (`cheque especial`) and credit cards.

![Per-modality error by model](assets/mae_by_modality.png)

### Explaining a single prediction (SHAP)

SHAP decomposes one forecast into additive, signed contributions. Here the
**PyTorch MLP** explains its high prediction for personal overdraft
(`pf_cheque_esp`, Jan 2016): last month's rate (`y_lag1`) does almost all the
work via the residual baseline, and the network only applies small nonlinear
corrections — a clear fingerprint of the momentum-driven, residual design.

![SHAP waterfall for the PyTorch MLP](assets/shap_mlp_waterfall.png)

## Stack

- **Python 3.14**
- **PyTorch 2.11 + CUDA 12.8** (`cu128`) on the GPU (RTX 50-series / Blackwell, `sm_120`)
- **DuckDB** as the single, file-based source of truth
- **XGBoost** (gradient boosting), **scikit-learn** (linear baseline), **statsmodels**
- **SHAP** for explanations, **matplotlib** for the figures

## Environment notes (the non-obvious bits)

- **The virtual environment lives OUTSIDE OneDrive.** OneDrive turns a `.venv`'s
  DLLs into cloud-only placeholders and imports fail with *"The cloud operation
  was not completed before the time-out period expired."* Keep the venv off
  OneDrive; the code/data stay in OneDrive.
- **GPU PyTorch runs under WSL2.** Windows Smart App Control blocks the unsigned
  Torch DLLs (`WinError 4551`), so the GPU model is trained in a WSL2 Ubuntu venv
  (the NVIDIA Windows driver passes through automatically — no extra install).
  The non-Torch models run fine in a native Windows venv.
- Run scripts with `PYTHONUTF8=1 PYTHONUNBUFFERED=1` (Windows console is cp1252).

```bash
# Linux / WSL2 (GPU)
python -m venv ~/venvs/ml-bacen && source ~/venvs/ml-bacen/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Pipeline (run in order)

| Step | Script | What it does |
|---|---|---|
| 0 | `00_check_env.py` | Verify GPU + autograd; PyTorch primer |
| 1 | `01_ingest.py` | BACEN SGS + IBGE → DuckDB (`data/bacen.duckdb`) |
| 2 | `02_features.py` | Leak-free feature engineering → `model_frame` |
| 3 | `03_backtest.py` | Expanding-window backtest of all 4 models |
| 4 | `04_intervals_report.py` | Conformal 80% intervals + per-modality error report |
| 5 | `05_shap.py` | SHAP explanations for XGBoost |
| 6 | `07_shap_mlp.py` | SHAP explanations for the PyTorch MLP (KernelExplainer) |

All outputs (CSV reports, figures) are written to a local, git-ignored `reports/`.

## Project layout

```
src/mlbacen/
  config.py        # all series codes & paths (verified against the live API)
  db.py            # DuckDB helpers
  ingest/          # SGS + SIDRA clients (chunked, retried)
  features.py      # leak-free feature engineering
  metrics.py       # statistical + business metrics
  intervals.py     # conformal prediction intervals
  plotting.py      # CVD-validated palette
  models/          # baseline (naive + linear), xgboost, torch_mlp
scripts/           # numbered, runnable pipeline steps (heavily commented)
data/              # bacen.duckdb  (git-ignored, regenerable)
reports/           # error reports, SHAP outputs, figures  (git-ignored, local)
```

## The data

- **Targets** (10 modalities): default rate (% overdue > 90 days), monthly, from
  SGS family `21082–21121` (aggregates + volatile/stable PF + PJ lines).
- **Macro drivers**: Selic meta (SGS 432), IPCA m/m (433) and 12m (13522),
  unemployment (IBGE SIDRA table 6381, PNAD Contínua).

## ML rigor notes

- **Temporal validation only** — expanding-window backtest, never a random split.
- **No leakage** — every feature is `shift ≥ 1` (past only); scalers are fit on
  the training fold only. A uniform 1-month publication lag is assumed and stated.
- **Honest uncertainty** — conformal intervals report coverage *and* sharpness.
- **Regression**, not classification — we predict a rate; imbalance & probability
  calibration belong to an optional classification reframing.

---

*A learning project — not investment advice.*

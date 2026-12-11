"""
Feature engineering — with explicit, auditable LEAKAGE control.

The whole credibility of a time-series model rests on one rule:

    To predict the target at month t, use ONLY information that would have
    been known before month t.

"Leakage" is any violation of that rule. It makes backtests look amazing and
production look terrible. Two kinds we guard against here:

  1. Look-ahead in FEATURES: every predictor for row t is a value from an
     EARLIER month. We build lags with .shift(k>=1) inside each modality, so
     no feature ever contains the current (or future) month.

  2. Look-ahead in PREPROCESSING (scaling, encoding): this is handled later in
     the backtest — scalers are fit on the training fold only. Nothing here
     peeks at the test period.

A timing note (honesty about the real world)
--------------------------------------------
Real publication lags are heterogeneous: the default rate for month t is only
released ~1 month after t, IPCA mid-next-month, PNADC ~1 month later, etc. A
fully production-faithful system would use "vintage" (real-time) data. We adopt
the standard textbook simplification — a uniform 1-month information lag (every
feature is shift>=1) — and we STATE it rather than hide it. That is enough to
teach leakage discipline without modeling the entire release calendar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# How far back we let the model look.
TARGET_LAGS = [1, 2, 3, 12]      # autoregressive memory incl. 1-year seasonality
TARGET_ROLL = [3, 6]             # rolling mean/std windows (on PAST values only)
MACRO_LAGS = [1, 2, 3]           # macro drivers, all strictly in the past

MACRO_KEYS = ["selic_meta", "ipca_mes", "ipca_12m", "desemprego"]


def _long_to_wide(series_month: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the long table into (targets wide, macro wide), indexed by date."""
    targets = series_month[series_month["kind"] == "target"]
    macro = series_month[series_month["kind"] == "macro"]

    tgt_wide = targets.pivot(index="date", columns="key", values="value").sort_index()
    mac_wide = macro.pivot(index="date", columns="key", values="value").sort_index()
    return tgt_wide, mac_wide


def _macro_features(mac_wide: pd.DataFrame) -> pd.DataFrame:
    """Lagged macro features (shared across all modalities)."""
    feats = {}
    for key in MACRO_KEYS:
        if key not in mac_wide.columns:
            continue
        col = mac_wide[key]
        for L in MACRO_LAGS:
            feats[f"{key}_lag{L}"] = col.shift(L)
        # 1-month change, itself lagged so it stays in the past
        feats[f"{key}_d1_lag1"] = col.diff().shift(1)
    out = pd.DataFrame(feats, index=mac_wide.index)
    return out


def build_modeling_frame(series_month: pd.DataFrame) -> pd.DataFrame:
    """
    Produce the long modeling table: one row per (modality, month) with the
    target y and all leak-free predictors.

    Columns:
      date, modality, y,
      y_lag{1,2,3,12}, y_roll{3,6}_mean, y_roll{3,6}_std, y_d1_lag1,
      <macro>_lag{1,2,3}, <macro>_d1_lag1,
      month_sin, month_cos
    """
    series_month = series_month.copy()
    series_month["date"] = pd.to_datetime(series_month["date"])
    tgt_wide, mac_wide = _long_to_wide(series_month)

    macro_feats = _macro_features(mac_wide)

    rows: list[pd.DataFrame] = []
    for modality in tgt_wide.columns:
        y = tgt_wide[modality]
        df = pd.DataFrame({"date": y.index, "modality": modality, "y": y.values})
        df = df.set_index("date")

        # --- autoregressive features: STRICTLY past (shift >= 1) ---
        for L in TARGET_LAGS:
            df[f"y_lag{L}"] = y.shift(L)
        # rolling stats computed on past values only: shift(1) THEN roll.
        past = y.shift(1)
        for w in TARGET_ROLL:
            df[f"y_roll{w}_mean"] = past.rolling(w).mean()
            df[f"y_roll{w}_std"] = past.rolling(w).std()
        df["y_d1_lag1"] = y.diff().shift(1)   # last observed month-over-month change

        # --- macro features (already lagged), joined by date ---
        df = df.join(macro_feats, how="left")

        # --- calendar seasonality as smooth cyclical features ---
        month = df.index.month
        df["month_sin"] = np.sin(2 * np.pi * month / 12)
        df["month_cos"] = np.cos(2 * np.pi * month / 12)

        rows.append(df.reset_index())

    frame = pd.concat(rows, ignore_index=True)

    # Drop the warm-up rows where lags/rolls are undefined (NaN). We require the
    # target and every feature to be present — no imputation of the past.
    feature_cols = [c for c in frame.columns if c not in ("date", "modality", "y")]
    frame = frame.dropna(subset=["y"] + feature_cols).reset_index(drop=True)
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """The predictor columns (everything except keys and the target)."""
    return [c for c in frame.columns if c not in ("date", "modality", "y")]

"""
Shared model plumbing: the design matrix and a leak-safe standardizer.

Two ideas every model here reuses:

1. DESIGN MATRIX. Our modeling table is long (one row per modality-month).
   To train ONE panel model across all modalities, we turn the categorical
   `modality` into one-hot columns (fixed category order, so train & test
   always have identical columns). Final X = [numeric features | modality one-hot].

2. LEAK-SAFE STANDARDIZING. Linear models and neural nets train far better when
   inputs have mean 0 / std 1. But the mean & std MUST be computed on the
   TRAINING fold only — never the whole dataset — or the test period leaks into
   preprocessing. `Standardizer` is fit on train and merely applied to test.
   (Trees/XGBoost don't need this; they're scale-invariant.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_design(frame: pd.DataFrame, feat_cols: list[str],
                 modalities: list[str]) -> tuple[np.ndarray, np.ndarray, int, list[str]]:
    """
    Return (X, y, n_numeric, column_names).

    `n_numeric` = how many leading columns are continuous features (the rest
    are 0/1 modality dummies). We standardize only those leading columns.
    """
    cat = pd.Categorical(frame["modality"], categories=modalities)
    dummies = pd.get_dummies(cat, prefix="mod").to_numpy(dtype=float)
    X_num = frame[feat_cols].to_numpy(dtype=float)
    X = np.hstack([X_num, dummies])
    y = frame["y"].to_numpy(dtype=float)
    names = list(feat_cols) + [f"mod_{m}" for m in modalities]
    return X, y, len(feat_cols), names


class Standardizer:
    """z-score the first `n_numeric` columns; leave one-hot dummies untouched."""

    def __init__(self, n_numeric: int):
        self.n = n_numeric
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        num = X[:, : self.n]
        self.mu = num.mean(axis=0)
        self.sd = num.std(axis=0)
        self.sd[self.sd == 0] = 1.0  # guard constant columns
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        out = X.copy()
        out[:, : self.n] = (out[:, : self.n] - self.mu) / self.sd
        return out

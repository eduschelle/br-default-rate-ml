"""
Baselines: seasonal-naive reference + linear regression (statistical model).

Every model in this project implements the same tiny interface so the backtest
can treat them interchangeably:

    m.fit(train_frame, feat_cols, modalities)         # learn from the past
    m.predict(test_frame, feat_cols, modalities)      # -> np.ndarray of y-hats

SeasonalNaive
    Predicts "same month last year" = the feature `y_lag12`. No fitting. This
    is the honest floor: if a complex model can't beat it, the complexity isn't
    earning its keep. It is also the denominator of MASE.

LinearModel
    Ordinary least squares on the standardized design matrix. Linear, fast,
    interpretable — the classic statistical approach. If the world were
    linear-in-lags, this would be hard to beat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .common import Standardizer, build_design


class SeasonalNaive:
    name = "naive_seasonal"

    def fit(self, train, feat_cols, modalities):
        return self  # nothing to learn

    def predict(self, test: pd.DataFrame, feat_cols, modalities) -> np.ndarray:
        # y_lag12 is literally the rate 12 months earlier.
        return test["y_lag12"].to_numpy(dtype=float)


class LinearModel:
    name = "linear"

    def __init__(self):
        self.scaler: Standardizer | None = None
        self.model = LinearRegression()

    def fit(self, train: pd.DataFrame, feat_cols, modalities) -> "LinearModel":
        X, y, n_num, _ = build_design(train, feat_cols, modalities)
        self.scaler = Standardizer(n_num).fit(X)
        self.model.fit(self.scaler.transform(X), y)
        return self

    def predict(self, test: pd.DataFrame, feat_cols, modalities) -> np.ndarray:
        X, _, _, _ = build_design(test, feat_cols, modalities)
        return self.model.predict(self.scaler.transform(X))

"""
Gradient boosting (XGBoost) — model #2.

Boosting builds an ensemble of shallow decision trees ADDED one at a time, each
new tree fitting the errors (gradients) the current ensemble still makes. The
result captures nonlinearities and feature interactions automatically — e.g.
"high Selic AND rising unemployment hurts cheque-especial more than consignado"
— without us hand-coding them.

Why no scaling? Trees split on thresholds ("selic > 10?"), so monotonic feature
scaling is irrelevant. We feed the raw design matrix. Modality one-hot columns
let the trees learn modality-specific behavior while still sharing the data.

Regularization here = shallow trees (max_depth), a modest learning_rate with a
bounded n_estimators, and subsampling of rows/columns — all guard against
overfitting the short history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .common import build_design


class GBoostModel:
    name = "xgboost"

    def __init__(self, random_state: int = 42):
        self.model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,          # shallow trees = weak learners, less overfit
            subsample=0.8,        # row subsampling (stochastic boosting)
            colsample_bytree=0.8, # feature subsampling
            reg_lambda=1.0,       # L2 on leaf weights
            objective="reg:squarederror",
            n_jobs=0,
            random_state=random_state,
        )

    def fit(self, train: pd.DataFrame, feat_cols, modalities) -> "GBoostModel":
        X, y, _, _ = build_design(train, feat_cols, modalities)
        self.model.fit(X, y)
        return self

    def predict(self, test: pd.DataFrame, feat_cols, modalities) -> np.ndarray:
        X, _, _, _ = build_design(test, feat_cols, modalities)
        return self.model.predict(X)

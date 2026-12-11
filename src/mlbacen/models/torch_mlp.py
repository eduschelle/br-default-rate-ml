"""
PyTorch MLP — model #3, and the PyTorch tutorial of this project.

A multilayer perceptron: input -> [Linear -> ReLU -> Dropout] x2 -> Linear(1).
It learns a nonlinear function from our features to the default rate.

The pieces, mapped to what you wanted to learn
----------------------------------------------
TENSORS      numpy arrays become torch.Tensor and move to the GPU once.
AUTOGRAD     loss.backward() computes every gradient automatically.
TRAIN LOOP   for each epoch: forward -> loss -> backward -> optimizer.step().
OPTIMIZER    Adam (adaptive per-parameter learning rates).
REGULARIZERS two of them:
               * weight_decay in Adam  = L2 penalty, shrinks weights.
               * nn.Dropout            = randomly zero activations while training,
                                         forcing redundancy (less overfitting).
GPU          everything runs on `cuda` if present.
EARLY STOP   we hold out the LAST few months of the training fold as a temporal
             validation set and stop when its loss stops improving — keeping the
             best weights. (This inner split is itself leak-free: validation is
             always later than train, earlier than the real test month.)

Regression note: we predict a continuous rate, so the loss is MSE. There is no
"probability" here and nothing to calibrate — those concepts belong to the
optional classification reframing, not to this model.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from .common import Standardizer, build_design

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class _Net(nn.Module):
    """The network itself. nn.Module tracks parameters and wires up autograd."""

    def __init__(self, n_in: int, hidden=(64, 32), p_drop: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(p_drop)]
            prev = h
        layers += [nn.Linear(prev, 1)]   # final layer -> single number (the rate)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)   # shape (batch,)


class TorchMLP:
    name = "mlp"

    def __init__(self, hidden=(64, 32), p_drop=0.1, lr=1e-3, weight_decay=1e-5,
                 max_epochs=400, patience=30, batch_size=128, val_months=12,
                 seed=42, residual=True):
        # residual=True: the net predicts the CHANGE from last month (y - y_lag1)
        # and we add y_lag1 back. This gives it a random-walk baseline — crucial
        # for highly persistent series — instead of forcing it to relearn the
        # near-identity mapping that linear/tree models get for free.
        self.cfg = dict(hidden=hidden, p_drop=p_drop, lr=lr,
                        weight_decay=weight_decay, max_epochs=max_epochs,
                        patience=patience, batch_size=batch_size,
                        val_months=val_months, seed=seed, residual=residual)
        self.scaler: Standardizer | None = None
        self.net: _Net | None = None

    # -- helpers ----------------------------------------------------------
    def _to_tensor(self, a: np.ndarray) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32, device=DEVICE)

    # -- fit --------------------------------------------------------------
    def fit(self, train: pd.DataFrame, feat_cols, modalities) -> "TorchMLP":
        torch.manual_seed(self.cfg["seed"])

        # Inner TEMPORAL validation split: last `val_months` dates of the fold.
        dates = np.sort(train["date"].unique())
        cut = dates[-self.cfg["val_months"]] if len(dates) > self.cfg["val_months"] else dates[-1]
        tr = train[train["date"] < cut]
        va = train[train["date"] >= cut]
        if len(va) == 0:            # tiny early folds: fall back to train-as-val
            tr, va = train, train

        Xtr, ytr, n_num, _ = build_design(tr, feat_cols, modalities)
        Xva, yva, _, _ = build_design(va, feat_cols, modalities)

        # Residual target: learn the CHANGE from last month, not the level.
        if self.cfg["residual"]:
            ytr = ytr - tr["y_lag1"].to_numpy(dtype=float)
            yva = yva - va["y_lag1"].to_numpy(dtype=float)

        # Standardize using TRAIN stats only (no leakage).
        self.scaler = Standardizer(n_num).fit(Xtr)
        Xtr_t = self._to_tensor(self.scaler.transform(Xtr))
        ytr_t = self._to_tensor(ytr)
        Xva_t = self._to_tensor(self.scaler.transform(Xva))
        yva_t = self._to_tensor(yva)

        self.net = _Net(Xtr.shape[1], self.cfg["hidden"], self.cfg["p_drop"]).to(DEVICE)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg["lr"],
                               weight_decay=self.cfg["weight_decay"])  # L2 reg
        loss_fn = nn.MSELoss()

        n = Xtr_t.shape[0]
        bs = self.cfg["batch_size"]
        best_val = float("inf")
        best_state = copy.deepcopy(self.net.state_dict())
        bad = 0

        for epoch in range(self.cfg["max_epochs"]):
            # ---- training pass (mini-batches, shuffled) ----
            self.net.train()                      # enable dropout
            perm = torch.randperm(n, device=DEVICE)
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                xb, yb = Xtr_t[idx], ytr_t[idx]
                opt.zero_grad()                   # clear old gradients
                pred = self.net(xb)               # forward
                loss = loss_fn(pred, yb)          # MSE
                loss.backward()                   # autograd: fill .grad
                opt.step()                        # update weights

            # ---- validation (no dropout, no grad) for early stopping ----
            self.net.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net(Xva_t), yva_t).item()

            if val_loss < best_val - 1e-6:
                best_val, bad = val_loss, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= self.cfg["patience"]:
                    break                         # early stop

        self.net.load_state_dict(best_state)      # restore best weights
        return self

    # -- predict ----------------------------------------------------------
    def predict(self, test: pd.DataFrame, feat_cols, modalities) -> np.ndarray:
        X, _, _, _ = build_design(test, feat_cols, modalities)
        Xt = self._to_tensor(self.scaler.transform(X))
        self.net.eval()
        with torch.no_grad():
            out = self.net(Xt).cpu().numpy()
        if self.cfg["residual"]:
            out = out + test["y_lag1"].to_numpy(dtype=float)   # add baseline back
        return out

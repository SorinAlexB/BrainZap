"""Is a neural network worth it here? OLS, a cross-validated lasso and a small PyTorch MLP on one tabular data set.

The data are the 442-patient diabetes data from scikit-learn (10 standardized features, a disease-progression target).
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn


def diabetes_split(seed: int = 0, test_size: float = 0.25):
    """Standardized features, raw target. Returns X_train, X_test, y_train, y_test."""
    X, y = load_diabetes(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed)
    sc = StandardScaler().fit(X_tr)
    return sc.transform(X_tr), sc.transform(X_te), y_tr, y_te


def scores(y_true, pred) -> dict:
    return {"mae": float(mean_absolute_error(y_true, pred)), "r2": float(r2_score(y_true, pred))}


def fit_ols(X_tr, y_tr):
    return LinearRegression().fit(X_tr, y_tr)


def fit_lasso_cv(X_tr, y_tr, seed: int = 0):
    return LassoCV(cv=5, random_state=seed, max_iter=50_000).fit(X_tr, y_tr)


def fit_mlp(X_tr, y_tr, hidden: int = 64, p_drop: float = 0.3, lr: float = 1e-3, weight_decay: float = 1e-3,
            max_epochs: int = 600, patience: int = 40, val_frac: float = 0.2, seed: int = 0):
    """One-hidden-layer MLP with dropout, full-batch Adam, early stopping on a validation slice.

    Returns (predict function on numpy arrays, number of epochs kept, number of parameters).
    The target is standardized for training and the predictions are mapped back.
    """
    torch.manual_seed(seed)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=val_frac, random_state=seed)
    mu, sd = y_fit.mean(), y_fit.std()
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    Xf, Xv, yf, yv = t(X_fit), t(X_val), t((y_fit - mu) / sd), t((y_val - mu) / sd)
    net = nn.Sequential(nn.Linear(X_tr.shape[1], hidden), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, best_epoch, wait = np.inf, None, 0, 0
    for epoch in range(max_epochs):
        net.train()
        opt.zero_grad()
        loss = ((net(Xf).squeeze(1) - yf) ** 2).mean()
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(Xv).squeeze(1) - yv) ** 2).mean())
        if v < best - 1e-6:
            best, best_state, best_epoch, wait = v, {k: p.clone() for k, p in net.state_dict().items()}, epoch + 1, 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(X):
        with torch.no_grad():
            return net(t(X)).squeeze(1).numpy() * sd + mu

    return predict, best_epoch, sum(p.numel() for p in net.parameters())

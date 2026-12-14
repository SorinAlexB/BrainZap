"""A small, fully seeded softmax-regression trainer used to generate runs for chapter 14.3."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_split(split_seed: int = 0):
    """The digits data, scaled to [0, 1], split 75/25. The split seed is fixed on purpose:
    a metric difference between runs should come from the parameters or the run seed."""
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    return train_test_split(X, y, test_size=0.25, random_state=split_seed, stratify=y)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_softmax(params: dict[str, Any], seed: int, run=None) -> dict[str, float]:
    """Minibatch SGD for multinomial logistic regression with L2 penalty.

    params: lr, l2, epochs, batch_size. Returns final metrics; logs per-epoch ones to `run`.
    """
    Xtr, Xva, ytr, yva = load_split()
    rng = np.random.default_rng(seed)
    n, d = Xtr.shape
    k = 10
    W = rng.normal(0, 0.01, size=(d, k))
    b = np.zeros(k)
    Y = np.eye(k)[ytr]
    for epoch in range(params["epochs"]):
        order = rng.permutation(n)
        for i in range(0, n, params["batch_size"]):
            idx = order[i:i + params["batch_size"]]
            P = _softmax(Xtr[idx] @ W + b)
            G = (P - Y[idx]) / len(idx)
            W -= params["lr"] * (Xtr[idx].T @ G + params["l2"] * W)
            b -= params["lr"] * G.sum(axis=0)
        loss = -np.log(_softmax(Xtr @ W + b)[np.arange(n), ytr]).mean()
        if run is not None:
            run.log_metric("train_loss", loss, step=epoch)
    P = _softmax(Xva @ W + b)
    out = {
        "train_loss": float(loss),
        "val_loss": float(-np.log(P[np.arange(len(yva)), yva]).mean()),
        "val_acc": float((P.argmax(axis=1) == yva).mean()),
    }
    if run is not None:
        for name in ("val_loss", "val_acc"):
            run.log_metric(name, out[name], step=params["epochs"] - 1)
    return out

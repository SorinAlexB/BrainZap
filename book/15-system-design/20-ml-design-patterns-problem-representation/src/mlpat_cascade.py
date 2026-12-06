"""Cascade patterns: routed segment models, noisy upstream models, hurdle models, bucketed regression (chapter 15.20)."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_predict


def make_returns(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Synthetic "days until an order is returned".

    3 order features. A rare segment (about 20% of rows, e.g. gifts) has a different relationship:
    regular: days = 10 + 3 x0 - 2 x1; gift: days = 40 - 6 x0 + 4 x2. The segment is not given;
    five noisy signals predict it, enough for roughly 85% accuracy.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    seg = (rng.random(n) < 0.2).astype(int)
    days = np.where(seg == 1, 40 - 6 * x[:, 0] + 4 * x[:, 2], 10 + 3 * x[:, 0] - 2 * x[:, 1]) + rng.normal(0, 1.0, n)
    signals = rng.normal(size=(n, 5)) + 0.6 * seg[:, None]
    return {"x": x, "seg": seg, "days": days, "signals": signals}


def segment_features(d: dict[str, np.ndarray]) -> np.ndarray:
    return d["signals"]


def routed_predict(models: dict[int, object], x: np.ndarray, route: np.ndarray) -> np.ndarray:
    """Send each row to the model of its (predicted or true) segment."""
    out = np.zeros(len(x))
    for s, m in models.items():
        mask = route == s
        if mask.any():
            out[mask] = m.predict(x[mask])
    return out


def fit_segment_models(x: np.ndarray, y: np.ndarray, route: np.ndarray, base=None) -> dict[int, object]:
    """One regressor per segment value, trained on the rows routed to it."""
    base = base or LinearRegression()
    return {s: clone(base).fit(x[route == s], y[route == s]) for s in np.unique(route)}


def cross_fitted_segments(sig: np.ndarray, seg: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Predicted segment for every training row from a classifier that did not see that row.

    Using in-sample predictions would make the routing look better in training than it is at serving time.
    """
    clf = LogisticRegression(max_iter=500)
    return cross_val_predict(clf, sig, seg, cv=folds, method="predict")


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# --- an upstream model whose output is the input of ours -------------------------------------------

def upstream_reader(true_value: np.ndarray, version: int = 1, seed: int = 0) -> np.ndarray:
    """A stand-in for a pre-trained upstream model (an OCR-like reader of a printed amount).

    Version 1 shrinks values toward 50 and adds noise; version 2 shrinks less and adds less noise.
    """
    rng = np.random.default_rng(seed + version)
    shrink, noise = (0.6, 6.0) if version == 1 else (0.85, 3.0)
    return 50 + shrink * (true_value - 50) + rng.normal(0, noise, len(true_value))


# --- hurdle model -----------------------------------------------------------------------------------

def make_rainfall(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Zero-inflated target: it rains with probability sigmoid(2 x0 - 0.5); the amount given rain is
    gamma-distributed with mean 4 + 3 x1 (clipped at 0.5 below)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-(2 * x[:, 0] - 0.5)))
    wet = rng.random(n) < p
    mean = np.maximum(4 + 3 * x[:, 1], 0.5)
    amount = rng.gamma(shape=4.0, scale=mean / 4.0)
    return {"x": x, "wet": wet.astype(int), "mm": np.where(wet, amount, 0.0)}


class HurdleModel:
    """Classifier for rain / no rain, then a regressor for the amount, trained on a chosen set of rows."""

    def __init__(self, train_on: str = "true"):
        self.train_on = train_on          # "true": rows that truly had rain; "predicted": rows the classifier flags
        self.clf = GradientBoostingClassifier(random_state=0)
        self.reg = HistGradientBoostingRegressor(random_state=0)

    def fit(self, x: np.ndarray, wet: np.ndarray, mm: np.ndarray) -> "HurdleModel":
        self.clf.fit(x, wet)
        if self.train_on == "predicted":
            pred = cross_val_predict(GradientBoostingClassifier(random_state=0), x, wet, cv=5)
            mask = pred == 1
        else:
            mask = wet == 1
        self.reg.fit(x[mask], mm[mask])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        wet = self.clf.predict(x) == 1
        out = np.zeros(len(x))
        if wet.any():
            out[wet] = self.reg.predict(x[wet])
        return out


# --- rare extreme targets: bucket, balance, regress inside each bucket -------------------------------

def make_heavy_tail(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Target is usually near 10 but about 4% of rows jump to a very different level.

    The chance of a jump rises steeply with feature 0, but it is not deterministic.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    spike = rng.random(n) < 1 / (1 + np.exp(-(3 * x[:, 0] - 6)))
    y = np.where(spike, 60 + 8 * x[:, 1], 10 + 2 * x[:, 1] + 1.5 * x[:, 2]) + rng.normal(0, 1.5, n)
    return x, y


def bucket_of(y: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """0 = under (y < lo), 1 = average, 2 = over (y > hi)."""
    return np.where(y < lo, 0, np.where(y > hi, 2, 1))

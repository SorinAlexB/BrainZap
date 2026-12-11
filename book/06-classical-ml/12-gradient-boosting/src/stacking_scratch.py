"""Chapter 6.12: stacking from scratch. Base models make out-of-fold predictions; a blender learns from them."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression


def make_nonlinear_mix(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Binary labels whose log-odds mix a linear part, a product of two features, a sine and a step.

    No single family fits all four parts: lines get the first, trees the product and step,
    smooth local averages the sine.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    w = np.array([1.0, -0.8, 0.6, 0, 0, 0.5, 0, 0])
    z = X @ w + 1.2 * X[:, 3] * X[:, 4] + np.sin(2 * X[:, 6]) + 1.0 * (X[:, 7] > 0.5) - 0.4
    return X, (rng.random(n) < 1 / (1 + np.exp(-1.5 * z))).astype(int)


def out_of_fold_proba(models, X, y, folds) -> np.ndarray:
    """P(class 1) for every training row from a model that never saw that row; one column per model.

    `folds` is a list of (train_idx, test_idx) pairs covering every row once.
    """
    X, y = np.asarray(X), np.asarray(y)
    out = np.zeros((len(X), len(models)))
    for train, test in folds:
        for j, m in enumerate(models):
            out[test, j] = clone(m).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return out


class StackScratch:
    """Binary stacking: blender fitted on out-of-fold probabilities; base models then refitted on all rows."""

    def __init__(self, models, blender=None, folds=None):
        self.models = models
        self.blender = blender if blender is not None else LogisticRegression()
        self.folds = folds

    def fit(self, X, y) -> "StackScratch":
        Z = out_of_fold_proba(self.models, X, y, self.folds)
        self.oof_ = Z
        self.blender_ = clone(self.blender).fit(Z, y)
        self.fitted_ = [clone(m).fit(X, y) for m in self.models]
        return self

    def transform(self, X) -> np.ndarray:
        """Base-model probabilities for new rows, from the models fitted on all training rows."""
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.fitted_])

    def predict_proba(self, X) -> np.ndarray:
        return self.blender_.predict_proba(self.transform(X))

    def predict(self, X) -> np.ndarray:
        return self.blender_.predict(self.transform(X))

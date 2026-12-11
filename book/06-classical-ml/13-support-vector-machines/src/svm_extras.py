"""Multi-class SVMs by one-versus-one and one-versus-rest, plus the loss functions behind SVM and SVR.

The two wrappers take any factory that returns a fresh binary classifier with fit,
decision_function and labels in {0, 1} (a scikit-learn estimator works), so they sit on top of
SVC(kernel="linear") or on our own soft-margin solver.
"""
from __future__ import annotations

from itertools import combinations
from typing import Callable

import numpy as np


def logistic_loss(margin: np.ndarray) -> np.ndarray:
    """log(1 + exp(-m)), computed without overflow."""
    return np.logaddexp(0.0, -np.asarray(margin, float))


def zero_one_loss(margin: np.ndarray) -> np.ndarray:
    return (np.asarray(margin, float) <= 0).astype(float)


def epsilon_insensitive_loss(residual: np.ndarray, eps: float) -> np.ndarray:
    """max(0, |r| - eps): no cost inside the tube of half-width eps."""
    return np.maximum(0.0, np.abs(np.asarray(residual, float)) - eps)


class OneVsOneScratch:
    """K(K-1)/2 pairwise classifiers; each votes for one class; ties go to the larger summed confidence."""

    def __init__(self, make_classifier: Callable):
        self.make_classifier = make_classifier

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.pairs_ = list(combinations(range(len(self.classes_)), 2))
        self.models_ = []
        for i, j in self.pairs_:
            keep = np.isin(y, self.classes_[[i, j]])
            target = (y[keep] == self.classes_[j]).astype(int)      # class j is the positive class
            self.models_.append(self.make_classifier().fit(X[keep], target))
        return self

    def votes(self, X):
        """(n, K) vote counts, and (n, K) confidence sums used only to break ties."""
        K = len(self.classes_)
        votes = np.zeros((X.shape[0], K))
        conf = np.zeros((X.shape[0], K))
        for (i, j), m in zip(self.pairs_, self.models_):
            d = m.decision_function(X)
            wins_j = d > 0
            votes[wins_j, j] += 1
            votes[~wins_j, i] += 1
            conf[:, i] -= d
            conf[:, j] += d
        return votes, conf

    def predict(self, X):
        votes, conf = self.votes(X)
        return self.classes_[np.argmax(votes + conf / (3 * (np.abs(conf) + 1)), axis=1)]


class OneVsRestScratch:
    """K classifiers, class k against the rest; predict the class whose classifier is most confident."""

    def __init__(self, make_classifier: Callable):
        self.make_classifier = make_classifier

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = [self.make_classifier().fit(X, (y == c).astype(int)) for c in self.classes_]
        return self

    def decision_function(self, X):
        return np.column_stack([m.decision_function(X) for m in self.models_])

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

"""The supervised learning setup in a few small pieces (chapter 6.1).

Data from a known distribution, a train/test split, two losses, two baselines,
a polynomial model, and the exact Bayes error of a simple classification problem.
"""
from __future__ import annotations

import math

import numpy as np


def true_function(x: np.ndarray) -> np.ndarray:
    """The unknown target f(x) = sin(2*pi*x) used throughout the chapter."""
    return np.sin(2 * np.pi * x)


def make_sine_data(n: int, noise: float = 0.3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Draw n points: x ~ Uniform(0, 1), y = sin(2*pi*x) + Normal(0, noise^2)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, size=n)
    y = true_function(x) + rng.normal(0.0, noise, size=n)
    return x, y


def train_test_split_scratch(*arrays: np.ndarray, test_size: float = 0.25, seed: int = 0):
    """Shuffle row indices once and cut them into a train part and a test part.

    Returns train_0, test_0, train_1, test_1, ... in the same order as
    scikit-learn's train_test_split. The test part has ceil(test_size * n) rows.
    """
    if not arrays:
        raise ValueError("need at least one array")
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("all arrays must have the same length")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be strictly between 0 and 1")
    n_test = math.ceil(test_size * n)
    perm = np.random.default_rng(seed).permutation(n)
    test_idx, train_idx = perm[:n_test], perm[n_test:]
    out = []
    for a in arrays:
        a = np.asarray(a)
        out.extend([a[train_idx], a[test_idx]])
    return out


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error: average of (y - y_hat)^2."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean((y_true - y_pred) ** 2))


def zero_one_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of wrong predictions (the error rate)."""
    return float(np.mean(np.asarray(y_true) != np.asarray(y_pred)))


class MeanRegressor:
    """Baseline regressor: always predicts the training mean of y."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MeanRegressor":
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.mean_)


class MajorityClassifier:
    """Baseline classifier: always predicts the most frequent training label.

    Ties go to the smallest label, as in scikit-learn's DummyClassifier.
    """

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MajorityClassifier":
        labels, counts = np.unique(y, return_counts=True)
        self.label_ = labels[np.argmax(counts)]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(len(x), self.label_)


class PolynomialRegressor:
    """Least-squares polynomial of a given degree in one input variable.

    Fits y ~ w0 + w1*x + ... + wd*x^d by minimising the mean squared error.
    """

    def __init__(self, degree: int):
        if degree < 0:
            raise ValueError("degree must be >= 0")
        self.degree = degree

    def _design(self, x: np.ndarray) -> np.ndarray:
        return np.vander(np.asarray(x, float), self.degree + 1, increasing=True)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PolynomialRegressor":
        self.coef_, *_ = np.linalg.lstsq(self._design(x), np.asarray(y, float), rcond=None)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._design(x) @ self.coef_


def standard_error(losses: np.ndarray) -> float:
    """Standard error of the mean of per-example losses: sd / sqrt(m)."""
    losses = np.asarray(losses, float)
    if len(losses) < 2:
        raise ValueError("need at least two losses")
    return float(np.std(losses, ddof=1) / math.sqrt(len(losses)))


def bayes_error_two_gaussians(mu0: float, mu1: float, sigma: float) -> float:
    """Lowest possible error rate when X | Y=k ~ Normal(mu_k, sigma^2) and P(Y=0) = P(Y=1).

    The best rule thresholds at the midpoint (mu0 + mu1) / 2, and each class
    lands on the wrong side with probability Phi(-|mu1 - mu0| / (2 sigma)).
    """
    z = -abs(mu1 - mu0) / (2 * sigma)
    return 0.5 * math.erfc(-z / math.sqrt(2))  # Phi(z) written with erfc


def make_two_gaussians(n: int, mu0: float = 0.0, mu1: float = 2.0, sigma: float = 1.0,
                       seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Draw n labelled points: Y ~ Bernoulli(0.5), X | Y=k ~ Normal(mu_k, sigma^2)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    x = np.where(y == 1, mu1, mu0) + rng.normal(0.0, sigma, size=n)
    return x, y

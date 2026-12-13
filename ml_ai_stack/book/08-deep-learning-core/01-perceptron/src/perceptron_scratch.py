"""The Rosenblatt perceptron from chapter 8.1, written with NumPy only."""
from __future__ import annotations

import numpy as np


def heaviside(z: np.ndarray | float) -> np.ndarray:
    """Step function: 1 where z >= 0, else 0."""
    return (np.asarray(z) >= 0).astype(int)


class Perceptron:
    """A single threshold unit trained with the perceptron learning rule.

    Labels are 0 or 1. The prediction is heaviside(w @ x + b). After each
    example, w += lr * (y - y_hat) * x and b += lr * (y - y_hat).
    """

    def __init__(self, n_features: int, lr: float = 1.0):
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.lr = lr
        self.mistakes_per_epoch: list[int] = []

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.w + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        return heaviside(self.decision_function(X))

    def step(self, x: np.ndarray, y: int) -> int:
        """Apply the learning rule to one example. Return 1 if it was a mistake."""
        error = y - int(heaviside(x @ self.w + self.b))
        if error != 0:
            self.w = self.w + self.lr * error * x
            self.b = self.b + self.lr * error
        return int(error != 0)

    def fit(self, X: np.ndarray, y: np.ndarray, max_epochs: int = 100) -> "Perceptron":
        """Cycle through the data in order until an epoch has no mistakes."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.mistakes_per_epoch = []
        for _ in range(max_epochs):
            mistakes = sum(self.step(xi, yi) for xi, yi in zip(X, y))
            self.mistakes_per_epoch.append(mistakes)
            if mistakes == 0:
                break
        return self


def sign_perceptron_epochs(X: np.ndarray, y_pm: np.ndarray, epochs: int,
                           lr: float = 1.0) -> tuple[np.ndarray, float]:
    """The +-1-label form that scikit-learn uses.

    A mistake is y * (w @ x + b) <= 0 (a score of exactly 0 counts as wrong);
    the update is w += lr * y * x, b += lr * y. Returns (w, b).
    """
    X = np.asarray(X, dtype=float)
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for xi, yi in zip(X, y_pm):
            if yi * (xi @ w + b) <= 0:
                w = w + lr * yi * xi
                b = b + lr * yi
    return w, b


def mistake_bound(X: np.ndarray, y_pm: np.ndarray, w_star: np.ndarray, b_star: float) -> float:
    """Novikoff's bound (R / gamma)^2 on the number of mistakes.

    Uses the augmented inputs (x, 1) so the bias is part of the weights.
    R is the largest augmented input norm, gamma the margin of the unit-norm
    separator (w_star, b_star). Raises ValueError if it does not separate.
    """
    Xa = np.hstack([np.asarray(X, dtype=float), np.ones((len(X), 1))])
    u = np.append(w_star, b_star)
    u = u / np.linalg.norm(u)
    margins = np.asarray(y_pm) * (Xa @ u)
    gamma = margins.min()
    if gamma <= 0:
        raise ValueError("(w_star, b_star) does not separate the data")
    R = np.linalg.norm(Xa, axis=1).max()
    return float((R / gamma) ** 2)

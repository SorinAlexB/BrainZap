"""Binary logistic regression from scratch (chapter 6.5).

The penalized objective matches scikit-learn's LogisticRegression with an L2
penalty (its default):

    J(w, b) = 0.5 * ||w||^2 + C * sum_i logloss(y_i, sigmoid(x_i^T w + b))

The intercept b is not penalized. C = inf means no penalty (plain maximum likelihood).
"""
from __future__ import annotations

import math

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-z)), computed without overflow for large |z|."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def log_loss_from_logits(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Per-example log-loss -[y log p + (1-y) log(1-p)] with p = sigmoid(z).

    Uses the identity loss = log(1 + exp(z)) - y z, evaluated with logaddexp,
    so it stays finite even when p rounds to exactly 0 or 1.
    """
    z = np.asarray(z, float)
    return np.logaddexp(0.0, z) - np.asarray(y, float) * z


def _augment(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    return np.column_stack([np.ones(len(X)), X])


def objective(theta: np.ndarray, X: np.ndarray, y: np.ndarray, C: float) -> float:
    """Penalized objective J at theta = (b, w)."""
    A = _augment(X)
    data = float(np.sum(log_loss_from_logits(y, A @ theta)))
    if math.isinf(C):
        return data
    return 0.5 * float(theta[1:] @ theta[1:]) + C * data


def gradient(theta: np.ndarray, X: np.ndarray, y: np.ndarray, C: float) -> np.ndarray:
    """Gradient of J: C * A^T (p - y) + (0, w)   (just A^T (p - y) when C = inf)."""
    A = _augment(X)
    g = A.T @ (sigmoid(A @ theta) - y)
    if math.isinf(C):
        return g
    reg = theta.copy()
    reg[0] = 0.0
    return C * g + reg


def hessian(theta: np.ndarray, X: np.ndarray, y: np.ndarray, C: float) -> np.ndarray:
    """Hessian of J: C * A^T diag(p(1-p)) A + diag(0, 1, ..., 1)."""
    A = _augment(X)
    p = sigmoid(A @ theta)
    H = A.T @ (A * (p * (1 - p))[:, None])
    if math.isinf(C):
        return H
    R = np.eye(len(theta))
    R[0, 0] = 0.0
    return C * H + R


def fit_newton(X: np.ndarray, y: np.ndarray, C: float = 1.0, max_iter: int = 50,
               tol: float = 1e-10) -> tuple[np.ndarray, int]:
    """Newton's method (equivalently, iteratively reweighted least squares).

    theta <- theta - H^{-1} g. Returns (theta, iterations used).
    """
    theta = np.zeros(np.asarray(X).shape[1] + 1)
    for it in range(1, max_iter + 1):
        g = gradient(theta, X, y, C)
        step = np.linalg.solve(hessian(theta, X, y, C), g)
        theta = theta - step
        if np.max(np.abs(step)) < tol:
            return theta, it
    return theta, max_iter


def fit_gradient_descent(X: np.ndarray, y: np.ndarray, C: float = 1.0, lr: float | None = None,
                         n_iter: int = 5000) -> tuple[np.ndarray, list[float]]:
    """Plain gradient descent on J. Returns (theta, objective before each step).

    The default step 1/L uses the bound L = C * lambda_max(A^T A) / 4 + 1 on the
    Hessian's largest eigenvalue, since p(1-p) <= 1/4.
    """
    A = _augment(X)
    if lr is None:
        c = 1.0 if math.isinf(C) else C
        L = c * np.linalg.eigvalsh(A.T @ A).max() / 4 + (0.0 if math.isinf(C) else 1.0)
        lr = 1.0 / L
    theta = np.zeros(A.shape[1])
    history = [objective(theta, X, y, C)]
    for _ in range(n_iter):
        theta = theta - lr * gradient(theta, X, y, C)
        history.append(objective(theta, X, y, C))
    return theta, history


class LogisticRegressionScratch:
    """Binary logistic regression with scikit-learn's L2 objective, fitted by Newton's method."""

    def __init__(self, C: float = 1.0, max_iter: int = 50):
        self.C, self.max_iter = C, max_iter

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionScratch":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("binary classification only")
        y01 = (y == self.classes_[1]).astype(float)
        theta, self.n_iter_ = fit_newton(X, y01, self.C, self.max_iter)
        self.intercept_, self.coef_ = float(theta[0]), theta[1:]
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """The log-odds x^T w + b."""
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) > 0, self.classes_[1], self.classes_[0])

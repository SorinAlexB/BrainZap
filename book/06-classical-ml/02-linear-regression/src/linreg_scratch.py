"""Linear regression from scratch: three exact solvers and gradient descent (chapter 6.2).

Conventions: X is an (n, p) array of inputs without a column of ones, y has
length n. Functions named fit_* take a design matrix A that already contains
whatever columns you want (use add_intercept to prepend ones) and return the
weight vector w minimising the mean squared error (1/n) * ||y - A w||^2.
"""
from __future__ import annotations

import numpy as np


def add_intercept(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones so that w[0] plays the role of the intercept."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return np.column_stack([np.ones(len(X)), X])


def mse_loss(A: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """(1/n) * ||y - A w||^2."""
    r = y - A @ w
    return float(r @ r / len(y))


def mse_gradient(A: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Gradient of the mean squared error: (2/n) * A^T (A w - y)."""
    return 2.0 / len(y) * (A.T @ (A @ w - y))


def fit_normal_equations(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve (A^T A) w = A^T y. Fast, but squares the condition number of A."""
    return np.linalg.solve(A.T @ A, A.T @ y)


def back_substitution(R: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve R w = b for an upper-triangular R with nonzero diagonal, last row first."""
    p = R.shape[0]
    w = np.zeros(p)
    for i in range(p - 1, -1, -1):
        if R[i, i] == 0:
            raise np.linalg.LinAlgError("R is singular: the columns of A are linearly dependent")
        w[i] = (b[i] - R[i, i + 1:] @ w[i + 1:]) / R[i, i]
    return w


def fit_qr(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares via the thin QR decomposition A = QR: solve R w = Q^T y."""
    Q, R = np.linalg.qr(A)  # reduced mode: Q is (n, p), R is (p, p)
    return back_substitution(R, Q.T @ y)


def fit_lstsq(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares via the SVD (NumPy's lstsq). Also handles rank-deficient A."""
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    return w


def max_stable_learning_rate(A: np.ndarray) -> float:
    """Gradient descent on the MSE converges for learning rates below 2 / L,
    where L = largest eigenvalue of the Hessian (2/n) A^T A."""
    L = np.linalg.eigvalsh(2.0 / len(A) * (A.T @ A)).max()
    return 2.0 / L


def fit_gradient_descent(A: np.ndarray, y: np.ndarray, lr: float, n_iter: int = 1000,
                         w0: np.ndarray | None = None, tol: float = 0.0
                         ) -> tuple[np.ndarray, list[float]]:
    """Full-batch gradient descent w <- w - lr * grad.

    Stops after n_iter steps or when the gradient norm drops below tol.
    Returns the weights and the loss before every step (plus the final loss).
    """
    w = np.zeros(A.shape[1]) if w0 is None else np.array(w0, float)
    history = [mse_loss(A, y, w)]
    for _ in range(n_iter):
        g = mse_gradient(A, y, w)
        if np.linalg.norm(g) < tol:
            break
        w = w - lr * g
        history.append(mse_loss(A, y, w))
    return w, history


def r2_score_scratch(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination: 1 - SS_res / SS_tot."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


class LinearRegressionScratch:
    """Ordinary least squares with an intercept, using a chosen solver.

    method: "normal", "qr", "lstsq", or "gd" (gradient descent on standardized
    inputs, then mapped back to the original units).
    """

    def __init__(self, method: str = "qr", lr: float | None = None, n_iter: int = 5000):
        if method not in {"normal", "qr", "lstsq", "gd"}:
            raise ValueError(f"unknown method {method!r}")
        self.method, self.lr, self.n_iter = method, lr, n_iter

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionScratch":
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y = np.asarray(y, float)
        if self.method == "gd":
            mu, sd = X.mean(axis=0), X.std(axis=0)
            sd[sd == 0] = 1.0
            A = add_intercept((X - mu) / sd)
            lr = self.lr if self.lr is not None else 0.9 * max_stable_learning_rate(A)
            w, self.loss_history_ = fit_gradient_descent(A, y, lr, self.n_iter, tol=1e-12)
            self.coef_ = w[1:] / sd
            self.intercept_ = float(w[0] - self.coef_ @ mu)
            return self
        A = add_intercept(X)
        solver = {"normal": fit_normal_equations, "qr": fit_qr, "lstsq": fit_lstsq}[self.method]
        w = solver(A, y)
        self.intercept_, self.coef_ = float(w[0]), w[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X @ self.coef_ + self.intercept_

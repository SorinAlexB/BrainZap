"""Linear regression from scratch: three exact solvers and gradient descent (chapter 6.2).

Conventions: X_raw is an (n, d) array of inputs without a column of ones, y has
length n. Functions named fit_* take a design matrix X that already contains
whatever columns you want (use add_intercept to prepend ones) and return the
weight vector w minimising the mean squared error (1/n) * ||y - X w||^2.
"""
from __future__ import annotations

import numpy as np


def add_intercept(X_raw: np.ndarray) -> np.ndarray:
    """Prepend a column of ones so that w[0] plays the role of the intercept."""
    X_raw = np.asarray(X_raw, float)
    if X_raw.ndim == 1:
        X_raw = X_raw.reshape(-1, 1)
    return np.column_stack([np.ones(len(X_raw)), X_raw])


def mse_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """(1/n) * ||y - X w||^2."""
    r = y - X @ w
    return float(r @ r / len(y))


def mse_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Gradient of the mean squared error: (2/n) * X^T (X w - y)."""
    return 2.0 / len(y) * (X.T @ (X @ w - y))


def fit_normal_equations(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve (X^T X) w = X^T y. Fast, but squares the condition number of X."""
    return np.linalg.solve(X.T @ X, X.T @ y)


def back_substitution(R: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve R w = b for an upper-triangular R with nonzero diagonal, last row first."""
    d = R.shape[0]
    w = np.zeros(d)
    for i in range(d - 1, -1, -1):
        if R[i, i] == 0:
            raise np.linalg.LinAlgError("R is singular: the columns of X are linearly dependent")
        w[i] = (b[i] - R[i, i + 1:] @ w[i + 1:]) / R[i, i]
    return w


def fit_qr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares via the thin QR decomposition X = QR: solve R w = Q^T y."""
    Q, R = np.linalg.qr(X)  # reduced mode: Q is (n, d), R is (d, d)
    return back_substitution(R, Q.T @ y)


def fit_lstsq(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares via the SVD (NumPy's lstsq). Also handles rank-deficient X."""
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return w


def max_stable_learning_rate(X: np.ndarray) -> float:
    """Gradient descent on the MSE converges for learning rates below 2 / L,
    where L = largest eigenvalue of the Hessian (2/n) X^T X."""
    L = np.linalg.eigvalsh(2.0 / len(X) * (X.T @ X)).max()
    return 2.0 / L


def fit_gradient_descent(X: np.ndarray, y: np.ndarray, lr: float, n_iter: int = 1000,
                         w0: np.ndarray | None = None, tol: float = 0.0
                         ) -> tuple[np.ndarray, list[float]]:
    """Full-batch gradient descent w <- w - lr * grad.

    Stops after n_iter steps or when the gradient norm drops below tol.
    Returns the weights and the loss before every step (plus the final loss).
    """
    w = np.zeros(X.shape[1]) if w0 is None else np.array(w0, float)
    history = [mse_loss(X, y, w)]
    for _ in range(n_iter):
        g = mse_gradient(X, y, w)
        if np.linalg.norm(g) < tol:
            break
        w = w - lr * g
        history.append(mse_loss(X, y, w))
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

    def fit(self, X_raw: np.ndarray, y: np.ndarray) -> "LinearRegressionScratch":
        X_raw = np.asarray(X_raw, float)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(-1, 1)
        y = np.asarray(y, float)
        if self.method == "gd":
            mu, sd = X_raw.mean(axis=0), X_raw.std(axis=0)
            sd[sd == 0] = 1.0
            X = add_intercept((X_raw - mu) / sd)
            lr = self.lr if self.lr is not None else 0.9 * max_stable_learning_rate(X)
            w, self.loss_history_ = fit_gradient_descent(X, y, lr, self.n_iter, tol=1e-12)
            self.coef_ = w[1:] / sd
            self.intercept_ = float(w[0] - self.coef_ @ mu)
            return self
        X = add_intercept(X_raw)
        solver = {"normal": fit_normal_equations, "qr": fit_qr, "lstsq": fit_lstsq}[self.method]
        w = solver(X, y)
        self.intercept_, self.coef_ = float(w[0]), w[1:]
        return self

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        X_raw = np.asarray(X_raw, float)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(-1, 1)
        return X_raw @ self.coef_ + self.intercept_

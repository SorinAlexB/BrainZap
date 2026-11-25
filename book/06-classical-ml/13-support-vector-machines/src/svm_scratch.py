"""Support vector machines from scratch.

- A linear soft-margin SVM trained by subgradient descent on the primal
  objective 0.5*||w||^2 + C * sum(max(0, 1 - y_i (w.x_i + b))).
- Kernel functions (linear, polynomial, RBF).
- A kernel SVM trained on the dual with SMO, using the maximal-violating-pair
  rule that LIBSVM (behind scikit-learn's SVC) also uses.

Labels are -1 and +1 throughout.
"""
from __future__ import annotations

import numpy as np


def hinge_loss(margins: np.ndarray) -> np.ndarray:
    """max(0, 1 - m) for functional margins m = y * f(x)."""
    return np.maximum(0.0, 1.0 - np.asarray(margins, dtype=float))


def primal_objective(w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray, C: float) -> float:
    """0.5*||w||^2 + C * sum of hinge losses (the soft-margin SVM objective)."""
    return float(0.5 * w @ w + C * hinge_loss(y * (X @ w + b)).sum())


def _check_labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if not np.all(np.isin(y, (-1.0, 1.0))):
        raise ValueError("labels must be -1 or +1")
    return y


class LinearSVMScratch:
    """Soft-margin linear SVM by full-batch subgradient descent.

    The objective is (lam/2)||w||^2 + (1/n) sum hinge, with lam = 1/(n*C); it is
    the usual C-form divided by n*C, so it has the same minimizer. The step size
    1/(lam*t) is the Pegasos schedule for a lam-strongly convex objective.
    We keep the iterate with the lowest objective seen.
    """

    def __init__(self, C: float = 1.0, n_iter: int = 2000):
        self.C = C
        self.n_iter = n_iter

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVMScratch":
        X = np.asarray(X, dtype=float)
        y = _check_labels(y)
        n, d = X.shape
        lam = 1.0 / (n * self.C)
        w, b = np.zeros(d), 0.0
        best = (np.inf, w.copy(), b)
        self.objective_: list[float] = []
        for t in range(1, self.n_iter + 1):
            margins = y * (X @ w + b)
            active = margins < 1                       # rows with nonzero hinge loss
            grad_w = lam * w - (y[active, None] * X[active]).sum(axis=0) / n
            grad_b = -y[active].sum() / n
            eta = 1.0 / (lam * t)
            w = w - eta * grad_w
            b = b - eta * grad_b
            obj = primal_objective(w, b, X, y, self.C)
            self.objective_.append(obj)
            if obj < best[0]:
                best = (obj, w.copy(), b)
        _, self.coef_, self.intercept_ = best
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, 1, -1)


def linear_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.asarray(A, float) @ np.asarray(B, float).T


def polynomial_kernel(A: np.ndarray, B: np.ndarray, degree: int = 3, gamma: float = 1.0,
                      coef0: float = 1.0) -> np.ndarray:
    """(gamma * <a, b> + coef0) ** degree."""
    return (gamma * linear_kernel(A, B) + coef0) ** degree


def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """exp(-gamma * ||a - b||^2)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


class KernelSVMScratch:
    """Soft-margin kernel SVM solved in the dual with SMO.

    Dual: minimize 0.5 * a^T Q a - sum(a), Q_ij = y_i y_j K(x_i, x_j),
    subject to 0 <= a_i <= C and sum(a_i y_i) = 0.
    Each step picks the maximal violating pair (i, j), moves along the
    feasible direction that changes only a_i and a_j, and clips to the box.
    """

    def __init__(self, C: float = 1.0, kernel: str = "rbf", gamma: float = 1.0,
                 degree: int = 3, coef0: float = 1.0, tol: float = 1e-6, max_iter: int = 100_000):
        self.C, self.kernel, self.gamma = C, kernel, gamma
        self.degree, self.coef0, self.tol, self.max_iter = degree, coef0, tol, max_iter

    def _k(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return linear_kernel(A, B)
        if self.kernel == "poly":
            return polynomial_kernel(A, B, self.degree, self.gamma, self.coef0)
        if self.kernel == "rbf":
            return rbf_kernel(A, B, self.gamma)
        raise ValueError(f"unknown kernel {self.kernel!r}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KernelSVMScratch":
        X = np.asarray(X, dtype=float)
        y = _check_labels(y)
        n, C = len(y), self.C
        K = self._k(X, X)
        alpha = np.zeros(n)
        G = -np.ones(n)                                # gradient of the dual objective, Q a - 1
        self.n_iter_ = 0
        for it in range(self.max_iter):
            minus_yG = -y * G
            up = ((y == 1) & (alpha < C)) | ((y == -1) & (alpha > 0))
            low = ((y == -1) & (alpha < C)) | ((y == 1) & (alpha > 0))
            i = int(np.flatnonzero(up)[np.argmax(minus_yG[up])])
            j = int(np.flatnonzero(low)[np.argmin(minus_yG[low])])
            gap = minus_yG[i] - minus_yG[j]
            if gap < self.tol:
                break
            curvature = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
            d = gap / curvature                        # unconstrained optimal step
            d = min(d, C - alpha[i] if y[i] == 1 else alpha[i])
            d = min(d, C - alpha[j] if y[j] == -1 else alpha[j])
            alpha[i] += y[i] * d
            alpha[j] -= y[j] * d
            G += d * y * (K[:, i] - K[:, j])
            self.n_iter_ = it + 1
        minus_yG = -y * G
        free = (alpha > 1e-8) & (alpha < C - 1e-8)
        if free.any():
            b = float(minus_yG[free].mean())
        else:
            up = ((y == 1) & (alpha < C)) | ((y == -1) & (alpha > 0))
            low = ((y == -1) & (alpha < C)) | ((y == 1) & (alpha > 0))
            b = float((minus_yG[up].max() + minus_yG[low].min()) / 2)
        sv = alpha > 1e-8
        self.alpha_ = alpha
        self.support_ = np.flatnonzero(sv)
        self.support_vectors_ = X[sv]
        self.dual_coef_ = (alpha * y)[sv]              # alpha_i * y_i, as in scikit-learn
        self.intercept_ = b
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self._k(np.asarray(X, float), self.support_vectors_) @ self.dual_coef_ + self.intercept_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0, 1, -1)

"""Kernels, Gram matrices, PSD checks and kernel ridge regression from scratch.

Kernel conventions match scikit-learn's sklearn.metrics.pairwise:
  linear:      k(x, z) = x . z
  polynomial:  k(x, z) = (gamma * x . z + coef0) ** degree
  rbf:         k(x, z) = exp(-gamma * ||x - z||^2)
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def linear_kernel(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Gram matrix of dot products, shape (len(X), len(Z))."""
    return np.asarray(X, float) @ np.asarray(Z, float).T


def polynomial_kernel(X: np.ndarray, Z: np.ndarray, degree: int = 3,
                      gamma: float = 1.0, coef0: float = 1.0) -> np.ndarray:
    """(gamma <x, z> + coef0)^degree."""
    return (gamma * linear_kernel(X, Z) + coef0) ** degree


def sq_distances(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Matrix of squared Euclidean distances, clipped at 0 against round-off."""
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    d2 = (X**2).sum(1)[:, None] + (Z**2).sum(1)[None, :] - 2 * X @ Z.T
    return np.maximum(d2, 0.0)


def rbf_kernel(X: np.ndarray, Z: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """exp(-gamma ||x - z||^2)."""
    return np.exp(-gamma * sq_distances(X, Z))


def poly2_features(X: np.ndarray, coef0: float = 1.0) -> np.ndarray:
    """Explicit feature map with phi(x) . phi(z) = (x . z + coef0)^2.

    phi(x) = [all products x_i x_j (i, j = 1..d), sqrt(2 coef0) x, coef0].
    """
    X = np.asarray(X, float)
    n, d = X.shape
    outer = (X[:, :, None] * X[:, None, :]).reshape(n, d * d)
    return np.hstack([outer, np.sqrt(2 * coef0) * X, np.full((n, 1), coef0)])


def is_psd(K: np.ndarray, tol: float = 1e-10) -> bool:
    """Symmetric with smallest eigenvalue >= -tol * max(1, largest |eigenvalue|)."""
    K = np.asarray(K, float)
    if K.shape[0] != K.shape[1] or not np.allclose(K, K.T, atol=1e-12):
        return False
    eig = np.linalg.eigvalsh(K)
    return bool(eig.min() >= -tol * max(1.0, np.abs(eig).max()))


def min_eigenvalue(K: np.ndarray) -> float:
    """Smallest eigenvalue of a symmetric matrix."""
    return float(np.linalg.eigvalsh(np.asarray(K, float)).min())


class KernelRidgeScratch:
    """Minimize sum_i (y_i - f(x_i))^2 + lam ||f||_H^2 over the RKHS of `kernel`.

    By the representer theorem f = sum_i alpha_i k(., x_i) with
    alpha = (K + lam I)^{-1} y, solved with a Cholesky factorization.
    """

    def __init__(self, kernel, lam: float = 1.0):
        if lam <= 0:
            raise ValueError("lam must be positive")
        self.kernel, self.lam = kernel, lam

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KernelRidgeScratch":
        self.X_ = np.asarray(X, float)
        K = self.kernel(self.X_, self.X_)
        self.K_ = K
        self.alpha_ = cho_solve(cho_factor(K + self.lam * np.eye(len(K))), np.asarray(y, float))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.kernel(np.asarray(X, float), self.X_) @ self.alpha_

    def rkhs_norm(self) -> float:
        """||f||_H = sqrt(alpha^T K alpha)."""
        return float(np.sqrt(self.alpha_ @ self.K_ @ self.alpha_))

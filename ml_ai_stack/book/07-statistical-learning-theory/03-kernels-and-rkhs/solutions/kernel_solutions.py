"""Reference solutions for the chapter 7.3 exercises.

Exercise 1. The map is not unique: any orthogonal transform Q phi(x) gives the
same inner products, and so does the 4-feature map (x1^2, x1 x2, x2 x1, x2^2).

Exercise 2.
(a) Kernel. min(x, z) = integral over t >= 0 of 1[t <= x] 1[t <= z] dt, an
    inner product of the functions t -> 1[t <= x] in L^2[0, inf).
(b) Not a kernel. For points 0 and 1 the Gram matrix is [[0, 1], [1, 0]] with
    eigenvalue -1.
(c) Kernel: a sum of a polynomial kernel and an RBF kernel.
(d) Not a kernel. k(x, x) = ||x||^2 - 1 < 0 for x = 0, and a kernel must have
    k(x, x) = ||phi(x)||^2 >= 0 (the 1 x 1 Gram matrix [-1] is not PSD).

Exercise 3 (LOO). Removing point i and refitting gives the same predictions as
fitting with y_i replaced by the LOO prediction yhat_{-i} (the fitted function
then needs no change). Linearity of yhat = H y gives
yhat_{-i} = yhat_i - H_ii (y_i - yhat_{-i}), which rearranges to
y_i - yhat_{-i} = (y_i - yhat_i) / (1 - H_ii).
"""
from __future__ import annotations

import numpy as np


def quad_features_2d(X: np.ndarray) -> np.ndarray:
    """phi(x) = (x1^2, sqrt(2) x1 x2, x2^2), so phi(x) . phi(z) = (x . z)^2."""
    X = np.asarray(X, float)
    return np.column_stack([X[:, 0] ** 2, np.sqrt(2) * X[:, 0] * X[:, 1], X[:, 1] ** 2])


def min_kernel(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Gram matrix of min(x_i, z_j) for 1-D inputs."""
    return np.minimum(np.asarray(x, float)[:, None], np.asarray(z, float)[None, :])


def krr_loo_residuals(K: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """(y_i - yhat_i) / (1 - H_ii) with H = K (K + lam I)^{-1}."""
    n = len(y)
    H = K @ np.linalg.solve(K + lam * np.eye(n), np.eye(n))
    return (y - H @ y) / (1 - np.diag(H))


def random_fourier_features(X: np.ndarray, n_features: int, gamma: float,
                            seed: int = 0) -> np.ndarray:
    """Z with Z Z^T approximating exp(-gamma ||x - z||^2)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    W = rng.normal(scale=np.sqrt(2 * gamma), size=(n_features, X.shape[1]))
    b = rng.uniform(0, 2 * np.pi, size=n_features)
    return np.sqrt(2.0 / n_features) * np.cos(X @ W.T + b)

"""Reference solutions for the chapter 6.13 exercises.

Exercise 1 (by hand). With w = (1, -1), b = 0:
  (2, 0), y=+1: f = 2, y*f = 2, hinge 0      (outside the margin)
  (1, 0), y=+1: f = 1, y*f = 1, hinge 0      (on the margin)
  (0, 0.5), y=+1: f = -0.5, y*f = -0.5, hinge 1.5 (misclassified)
  (0, 1), y=-1: f = -1, y*f = 1, hinge 0     (on the margin)
The objective with C = 1 is 0.5*||w||^2 + 1.5 = 1 + 1.5 = 2.5. Only (0, 0.5)
has y*f < 1, so it is the only point in the hinge subgradient. If this (w, b)
were the optimum, complementary slackness would allow alpha > 0 only for points
with y*f <= 1: (1, 0), (0, 0.5), (0, 1). The point (2, 0) has y*f > 1, so its
alpha would be 0 and moving it (keeping y*f >= 1) would not change the fit.

Exercise 3 (count). For d = 30 the map has 1 + 30 + 30*31/2 = 496 features,
and computing phi(x).phi(z) costs about 2*496 operations, while the kernel
(x.z + 1)^2 costs one 30-dimensional inner product (about 60 operations).
For degree p the gap grows like d^p.

Exercise 4 (why average). Each stochastic step uses one random row, so the
last iterate keeps jumping around the optimum by an amount set by the step
size; averaging the later iterates cancels much of that noise.

Exercise 5 (why PSD). The dual minimizes 0.5 a^T Q a - sum(a) with
Q_ij = y_i y_j K_ij. If K has a negative eigenvalue, so does Q (Q = D K D with
D = diag(y)), the objective is no longer convex, the box-constrained problem can
have several local optima, and there is no feature space in which the solution
is a maximum-margin hyperplane. SMO may still return something, but none of the
SVM guarantees apply.
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np


def poly2_feature_map(x: np.ndarray) -> np.ndarray:
    """Explicit features phi with phi(x).phi(z) = (x.z + 1)^2, for any dimension d.

    Expanding (1 + sum_i x_i z_i)^2 gives 1 + 2 sum x_i z_i + sum_i x_i^2 z_i^2
    + 2 sum_{i<j} x_i x_j z_i z_j, so phi = (1, sqrt2 x_i, x_i^2, sqrt2 x_i x_j).
    Its length is 1 + d + d(d+1)/2.
    """
    x = np.asarray(x, dtype=float)
    feats = [1.0]
    feats += list(np.sqrt(2) * x)
    for i, j in combinations_with_replacement(range(len(x)), 2):
        feats.append(x[i] * x[j] if i == j else np.sqrt(2) * x[i] * x[j])
    return np.array(feats)


def weights_from_dual(dual_coef: np.ndarray, support_vectors: np.ndarray) -> np.ndarray:
    """For a linear kernel, w = sum_i alpha_i y_i x_i over the support vectors."""
    return np.asarray(dual_coef, float) @ np.asarray(support_vectors, float)


def pegasos(X: np.ndarray, y: np.ndarray, lam: float, n_epochs: int = 20, seed: int = 0):
    """Stochastic Pegasos: one random row per step, step size 1/(lam*t).

    Minimizes (lam/2)||w||^2 + mean hinge loss. The bias is handled by
    appending a constant feature 1 (so it is lightly regularized).
    Returns (w, b) from the average of the second half of the iterates,
    which is much less noisy than the last iterate.
    """
    rng = np.random.default_rng(seed)
    Xb = np.column_stack([np.asarray(X, float), np.ones(len(X))])
    y = np.asarray(y, float)
    n, d = Xb.shape
    w = np.zeros(d)
    total = n_epochs * n
    avg, count = np.zeros(d), 0
    for t in range(1, total + 1):
        i = rng.integers(n)
        eta = 1.0 / (lam * t)
        if y[i] * (Xb[i] @ w) < 1:
            w = (1 - eta * lam) * w + eta * y[i] * Xb[i]
        else:
            w = (1 - eta * lam) * w
        if t > total // 2:
            avg += w
            count += 1
    avg /= count
    return avg[:-1], float(avg[-1])


def is_psd(K: np.ndarray, tol: float = 1e-10) -> bool:
    """True if K is symmetric and its smallest eigenvalue is >= -tol."""
    K = np.asarray(K, float)
    return bool(np.allclose(K, K.T) and np.linalg.eigvalsh(K).min() >= -tol)


def sigmoid_kernel(A: np.ndarray, B: np.ndarray, gamma: float = 1.0, coef0: float = 0.0) -> np.ndarray:
    """tanh(gamma * <a, b> + coef0). Not positive semidefinite in general."""
    return np.tanh(gamma * np.asarray(A, float) @ np.asarray(B, float).T + coef0)

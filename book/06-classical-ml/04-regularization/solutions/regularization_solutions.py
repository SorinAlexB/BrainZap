"""Reference solutions for the chapter 6.4 exercises.

Exercise 1 (derivation). J(w) = ||y - Xw||^2 + alpha ||w||^2 has gradient
-2 X^T (y - Xw) + 2 alpha w. Setting it to zero gives (X^T X + alpha I) w = X^T y.
If column B duplicates column A, any w with the same w_A + w_B fits equally
well, and the penalty w_A^2 + w_B^2 for a fixed sum is smallest when
w_A = w_B, so ridge splits the weight equally.

Exercise 2 (derivation). If X^T X = n I (orthogonal columns, each with
||x_j||^2 = n), the lasso objective separates into p one-dimensional problems
(1/2) w_j^2 - rho_j w_j + alpha |w_j| with rho_j = x_j^T y / n, whose solution is
S(rho_j, alpha). Ridge in scikit-learn's scaling gives x_j^T y / (n + alpha).

Exercise 4 (answers). df(0) = p = 10 (the rank of X): plain least squares.
Each term d^2 / (d^2 + alpha) falls as alpha grows, so df falls toward 0. On
the standardized diabetes data df = 5 at alpha of about 253.

Exercise 5 (answer). One ISTA iteration costs two matrix-vector products with
X, about the same as one coordinate-descent sweep. At alpha = 1 coordinate
descent agrees with the exact answer to about 1e-6 after 30 sweeps; ISTA
needs roughly 250-300 iterations for the same accuracy. The correlated diabetes
features make the problem ill-conditioned, which slows any method that moves
all coordinates along the gradient (chapter 6.2); exact one-coordinate
minimization is less affected.
"""
from __future__ import annotations

import numpy as np

from regularization_scratch import elastic_net_cd, lasso_cd, ridge_closed_form, soft_threshold


def ridge_duplicate_split(X: np.ndarray, y: np.ndarray, j: int, alpha: float) -> np.ndarray:
    """Exercise 1: ridge weights after appending a copy of column j."""
    X2 = np.column_stack([X, X[:, j]])
    w, _ = ridge_closed_form(X2, y, alpha)
    return w


def orthonormal_solutions(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 2: (lasso, ridge) weights when X is centred with X^T X = n I."""
    n = len(y)
    yc = y - y.mean()
    rho = X.T @ yc / n
    return soft_threshold(rho, alpha), X.T @ yc / (n + alpha)


def grouping_demo(seed: int = 0, n: int = 200, alpha: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 3: lasso and elastic-net weights on two nearly identical columns.

    y = x1 + x2 + noise with x2 = x1 + tiny noise, plus three noise features.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = x1 + rng.normal(0, 0.01, n)
    X = np.column_stack([x1, x2, rng.normal(size=(n, 3))])
    y = x1 + x2 + rng.normal(0, 1, n)
    w_lasso, _, _ = lasso_cd(X, y, alpha)
    w_enet, _, _ = elastic_net_cd(X, y, alpha, l1_ratio=0.2)
    return w_lasso, w_enet


def ridge_df(X: np.ndarray, alpha: float) -> float:
    """Exercise 4: effective degrees of freedom sum_j d_j^2 / (d_j^2 + alpha) of ridge."""
    d = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    return float(np.sum(d ** 2 / (d ** 2 + alpha)))


def lasso_ista(X: np.ndarray, y: np.ndarray, alpha: float, n_iter: int = 5000) -> np.ndarray:
    """Exercise 5: lasso by proximal gradient descent (ISTA).

    Take a gradient step on the smooth part (1/2n)||y - Xw||^2 with step 1/L,
    where L = largest eigenvalue of X^T X / n, then soft-threshold by alpha / L.
    """
    X = np.asarray(X, float) - np.mean(X, axis=0)
    yc = np.asarray(y, float) - np.mean(y)
    n = len(yc)
    L = np.linalg.eigvalsh(X.T @ X / n).max()
    w = np.zeros(X.shape[1])
    for _ in range(n_iter):
        grad = X.T @ (X @ w - yc) / n
        w = soft_threshold(w - grad / L, alpha / L)
    return w

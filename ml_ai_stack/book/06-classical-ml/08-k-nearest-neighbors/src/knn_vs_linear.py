"""Linear regression versus k-nearest neighbours as the truth gets curved and the dimension grows (chapter 6.8, Step 8)."""
from __future__ import annotations

import numpy as np

from knn_scratch import KNNRegressor


def true_function(x1: np.ndarray, curve: float) -> np.ndarray:
    """f(x1) = 1 + 2 x1 + curve * (x1^2 - 1/3) on x1 in [-1, 1]; curve = 0 is a straight line.

    The quadratic is centred (its mean over [-1, 1] is 1/3) so the intercept does not move with `curve`.
    """
    return 1 + 2 * x1 + curve * (x1 ** 2 - 1 / 3)


def draw(n: int, n_noise: int, curve: float, noise: float, rng: np.random.Generator):
    """Features x1 and n_noise irrelevant ones, all Uniform[-1, 1]; y = f(x1) + Normal(0, noise^2)."""
    X = rng.uniform(-1, 1, size=(n, 1 + n_noise))
    return X, true_function(X[:, 0], curve) + rng.normal(0, noise, n)


def ols_test_mse(X_tr, y_tr, X_te, y_te) -> float:
    A = np.column_stack([np.ones(len(X_tr)), X_tr])
    b = np.linalg.lstsq(A, y_tr, rcond=None)[0]
    return float(np.mean((y_te - np.column_stack([np.ones(len(X_te)), X_te]) @ b) ** 2))


def knn_test_mse_by_k(X_tr, y_tr, X_te, y_te, ks) -> np.ndarray:
    return np.array([np.mean((y_te - KNNRegressor(k=k).fit(X_tr, y_tr).predict(X_te)) ** 2) for k in ks])


def compare(n_noise: int, curve: float, n_train: int = 100, n_test: int = 5000, noise: float = 0.5,
            n_reps: int = 10, ks=(1, 2, 3, 5, 8, 12, 20, 30, 50), seed: int = 0):
    """Mean test MSE of OLS, and of kNN at its best k (best on the test set: flattering to kNN), over n_reps data sets."""
    rng = np.random.default_rng(seed)
    ols, knn, best_k = [], [], []
    for _ in range(n_reps):
        X_tr, y_tr = draw(n_train, n_noise, curve, noise, rng)
        X_te, y_te = draw(n_test, n_noise, curve, noise, rng)
        ols.append(ols_test_mse(X_tr, y_tr, X_te, y_te))
        by_k = knn_test_mse_by_k(X_tr, y_tr, X_te, y_te, ks)
        knn.append(by_k.min())
        best_k.append(ks[int(np.argmin(by_k))])
    return float(np.mean(ols)), float(np.mean(knn)), float(np.median(best_k))

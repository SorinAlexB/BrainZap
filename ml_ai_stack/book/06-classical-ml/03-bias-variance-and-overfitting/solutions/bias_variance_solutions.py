"""Reference solutions for the chapter 6.3 exercises.

Exercise 1 (derivation). Let y_1..y_n be i.i.d. with mean mu and variance
sigma^2, and estimate mu by c * ybar. Then E[c ybar] = c mu, so
bias^2 = (1 - c)^2 mu^2 and Var(c ybar) = c^2 sigma^2 / n. The MSE
(1 - c)^2 mu^2 + c^2 sigma^2 / n is a parabola in c; setting its derivative
-2 (1 - c) mu^2 + 2 c sigma^2 / n to zero gives c* = mu^2 / (mu^2 + sigma^2 / n),
which is below 1: accepting a little bias buys a larger cut in variance.
(c* depends on the unknown mu, so this is an illustration, not an estimator.)
"""
from __future__ import annotations

import numpy as np

from bias_variance import BiasVariance, poly_fit_predict, target


def shrinkage_mse(c: float, mu: float, sigma: float, n: int) -> float:
    """Exercise 1: MSE of the estimator c * ybar of mu."""
    return (1 - c) ** 2 * mu ** 2 + c ** 2 * sigma ** 2 / n


def best_shrinkage(mu: float, sigma: float, n: int) -> float:
    """Exercise 1: the c that minimises shrinkage_mse."""
    return mu ** 2 / (mu ** 2 + sigma ** 2 / n)


def knn_method(k: int):
    """Exercise 2: fit_predict for k-nearest-neighbour regression in one dimension."""
    def fit_predict(x, y, x_eval):
        d = np.abs(np.asarray(x_eval)[:, None] - np.asarray(x)[None, :])
        idx = np.argsort(d, axis=1, kind="stable")[:, :k]
        return np.asarray(y)[idx].mean(axis=1)
    return fit_predict


def pointwise_terms(result: BiasVariance, x_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 3: squared bias and variance at each evaluation point."""
    mean_pred = result.predictions.mean(axis=0)
    return (target(x_eval) - mean_pred) ** 2, result.predictions.var(axis=0)


def bagged_method(base_method, n_bags: int = 25, seed: int = 0):
    """Exercise 4: average base_method's predictions over bootstrap resamples.

    Each bag draws n training points with replacement, fits base_method on
    them, and predicts at x_eval; the bagged prediction is the mean over bags.
    Averaging helps unstable methods (1-nearest neighbour, deep trees), whose
    fits jump when a few points change. Least squares is linear in y and
    already stable, so bootstrapping it only adds the noise of resampling.
    """
    rng = np.random.default_rng(seed)

    def fit_predict(x, y, x_eval):
        n = len(x)
        preds = []
        for _ in range(n_bags):
            idx = rng.integers(0, n, n)
            preds.append(base_method(x[idx], y[idx], x_eval))
        return np.mean(preds, axis=0)
    return fit_predict

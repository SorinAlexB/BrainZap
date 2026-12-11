"""Reference solutions for the chapter 6.1 exercises.

Exercise 1 (written). Predicting with the true f leaves only the noise, so the
risk is E[(f(x) + eps - f(x))^2] = E[eps^2] = Var(eps) = sigma^2. With
sigma = 0.5 that is 0.25. A training MSE below sigma^2 means the model has
fitted part of the noise in those particular points.
"""
from __future__ import annotations

import math

import numpy as np

from learning_setup import PolynomialRegressor, bayes_error_two_gaussians, mse, true_function


def risk_of_true_function(noise: float, n: int = 200_000, seed: int = 0) -> float:
    """Exercise 1: Monte Carlo estimate of the risk of predicting with f itself."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = true_function(x) + rng.normal(0, noise, n)
    return mse(y, true_function(x))


def bayes_error_by_gap(gaps: list[float], sigma: float = 1.0) -> list[float]:
    """Exercise 2: Bayes error of two equal-prior Gaussians as their means move apart."""
    return [bayes_error_two_gaussians(0.0, g, sigma) for g in gaps]


def stratified_split(y: np.ndarray, test_size: float = 0.25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 3: train and test indices with each class split in the same proportion.

    For each class with n_c members, round(test_size * n_c) of them go to test.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    train, test = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        k = int(round(test_size * len(idx)))
        test.append(idx[:k])
        train.append(idx[k:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test))


def n_test_for_margin(accuracy: float, margin: float, z: float = 1.96) -> int:
    """Exercise 4: test examples needed so a 95% interval for accuracy is +/- margin.

    The standard error of an accuracy p on m examples is sqrt(p(1-p)/m); solve
    z * sqrt(p(1-p)/m) <= margin for m.
    """
    if not 0 < margin < 1:
        raise ValueError("margin must be in (0, 1)")
    return math.ceil(z ** 2 * accuracy * (1 - accuracy) / margin ** 2)


def average_train_mse_linear_truth(n: int, degree: int, noise: float = 1.0,
                                   sims: int = 2000, seed: int = 0) -> float:
    """Exercise 5: average training MSE when the truth is y = 1 + 2x + noise.

    When the model class contains the truth, least squares with p = degree + 1
    parameters has E[train MSE] = noise^2 * (n - p) / n exactly, below noise^2.
    """
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(sims):
        x = rng.uniform(0, 1, n)
        y = 1 + 2 * x + rng.normal(0, noise, n)
        m = PolynomialRegressor(degree).fit(x, y)
        total += mse(y, m.predict(x))
    return total / sims


def optimism(degree: int, n: int = 30, sims: int = 300, noise: float = 0.3, seed: int = 0) -> float:
    """Exercise 5: average of (true risk - training MSE) for the sine problem."""
    rng = np.random.default_rng(seed)
    x_big = rng.uniform(0, 1, 20_000)
    y_big = true_function(x_big) + rng.normal(0, noise, x_big.size)
    gaps = []
    for _ in range(sims):
        x = rng.uniform(0, 1, n)
        y = true_function(x) + rng.normal(0, noise, n)
        m = PolynomialRegressor(degree).fit(x, y)
        gaps.append(mse(y_big, m.predict(x_big)) - mse(y, m.predict(x)))
    return float(np.mean(gaps))

"""Reference solutions for the chapter 7.7 exercises.

Exercise 1. One noise-free observation y0 at x0. K = sf2, K* = k(x0, x*), so
mean = k(x*, x0) y0 / sf2 and var = sf2 - k(x*, x0)^2 / sf2. With ell = sf2 = 1,
x0 = 0, y0 = 1, x* = 1: k = exp(-1/2) = 0.6065, mean = 0.6065,
var = 1 - exp(-1) = 0.6321 (std 0.7951).

Exercise 2. One noisy observation y0 at x0, evaluated at x* = x0:
mean = sf2 y0 / (sf2 + sn2) and var = sf2 - sf2^2 / (sf2 + sn2) = sf2 sn2 / (sf2 + sn2).
As sn2 -> 0 the mean -> y0 and var -> 0 (interpolation); as sn2 -> infinity the
mean -> 0 and var -> sf2 (the observation is ignored). With repeated
observations at the same x the variance falls like sn2 / n: each copy is new
information about f(x0).

Exercise 3. Samples from a Matern-3/2 GP are once (mean-square) differentiable
and look rough at small scales; SE samples are infinitely differentiable and
look unrealistically smooth for most physical measurements (Rasmussen and
Williams 2006, section 4.2.1). The SE kernel can therefore force a long
length-scale or a large noise estimate to explain small-scale wiggles.

Exercise 4. A periodic kernel makes f(x) and f(x + p) perfectly correlated,
so the posterior repeats the pattern seen in the data; the SE kernel's
correlation decays with distance, so its mean returns to 0 away from the data.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import norm

from gp_regression import fit_hyperparameters, gp_predict, sq_dists


def posterior_one_point(x_star: float, x0: float, y0: float, ell: float = 1.0,
                        sf2: float = 1.0) -> tuple[float, float]:
    """Exercise 1: posterior mean and variance at x_star after one exact observation."""
    k = sf2 * np.exp(-0.5 * (x_star - x0) ** 2 / ell**2)
    return float(k * y0 / sf2), float(sf2 - k**2 / sf2)


def one_noisy_point(y0: float, sf2: float, sn2: float) -> tuple[float, float]:
    """Exercise 2: posterior mean and variance of f(x0) after one noisy observation at x0."""
    return sf2 * y0 / (sf2 + sn2), sf2 * sn2 / (sf2 + sn2)


def matern32_kernel(X: np.ndarray, Z: np.ndarray, ell: float = 1.0, sf2: float = 1.0) -> np.ndarray:
    """Exercise 3: Matern nu = 3/2, sf2 (1 + sqrt(3) r / ell) exp(-sqrt(3) r / ell)."""
    a = np.sqrt(3.0) * np.sqrt(sq_dists(X, Z)) / ell
    return sf2 * (1 + a) * np.exp(-a)


def periodic_kernel(X: np.ndarray, Z: np.ndarray, ell: float = 1.0, period: float = 1.0,
                    sf2: float = 1.0) -> np.ndarray:
    """Exercise 4: periodic kernel sf2 exp(-2 sin^2(pi r / period) / ell^2) (sklearn's ExpSineSquared)."""
    r = np.sqrt(sq_dists(X, Z))
    return sf2 * np.exp(-2 * np.sin(np.pi * r / period) ** 2 / ell**2)


def extrapolation_rmse(kernel: Callable[[np.ndarray, np.ndarray], np.ndarray], x_train: np.ndarray,
                       y_train: np.ndarray, x_test: np.ndarray, f_test: np.ndarray,
                       sn2: float) -> float:
    """Exercise 4: RMSE of the GP posterior mean at x_test for any kernel function."""
    X, Xs = x_train[:, None], x_test[:, None]
    mean, _, _ = gp_predict(kernel(X, X), kernel(X, Xs), kernel(Xs, Xs), y_train, sn2)
    return float(np.sqrt(np.mean((mean - f_test) ** 2)))


def expected_improvement(mu: np.ndarray, sigma: np.ndarray, best: float) -> np.ndarray:
    """Exercise 5: E[max(best - f, 0)] for f ~ N(mu, sigma^2) (minimization)."""
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (best - mu) / sigma
        ei = (best - mu) * norm.cdf(z) + sigma * norm.pdf(z)
    return np.where(sigma > 0, ei, np.maximum(best - mu, 0.0))


def bayes_opt(f: Callable[[np.ndarray], np.ndarray], lo: float, hi: float, n_init: int = 3,
              n_iter: int = 10, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 5: minimize f on [lo, hi] with a GP and expected improvement on a 501-point grid.

    Hyperparameters are refitted by maximum marginal likelihood after every evaluation.
    Returns all evaluated inputs and values, in order.
    """
    rng = np.random.default_rng(seed)
    grid = np.linspace(lo, hi, 501)
    xs = list(rng.uniform(lo, hi, n_init))
    ys = list(f(np.array(xs)))
    for _ in range(n_iter):
        X, y = np.array(xs)[:, None], np.array(ys)
        y_mean = y.mean()
        theta, _ = fit_hyperparameters(X, y - y_mean, np.log([0.3 * (hi - lo), 1.0, 1e-2]),
                                       n_restarts=2, seed=seed)
        ell, sf2, sn2 = np.exp(theta)

        def k(A, B):
            return sf2 * np.exp(-0.5 * sq_dists(A, B) / ell**2)

        G = grid[:, None]
        mu, cov, _ = gp_predict(k(X, X), k(X, G), k(G, G), y - y_mean, sn2)
        sigma = np.sqrt(np.clip(np.diag(cov), 0, None))
        ei = expected_improvement(mu + y_mean, sigma, float(y.min()))
        x_next = grid[int(np.argmax(ei))]
        xs.append(x_next)
        ys.append(float(f(np.array([x_next]))[0]))
    return np.array(xs), np.array(ys)

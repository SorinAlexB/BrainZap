"""Chapter 3.4: expectation, variance, covariance, and the covariance matrix from scratch."""
from __future__ import annotations

import math
from typing import Callable, Iterable

import numpy as np


def expectation(pmf: dict, g: Callable | None = None):
    """E[g(X)] = sum_x g(x) p(x) for a PMF {x: p(x)} (LOTUS). g defaults to the identity."""
    g = g or (lambda x: x)
    return sum(g(x) * p for x, p in pmf.items())


def variance(pmf: dict):
    """Var[X] = E[(X - mu)^2] for a PMF."""
    mu = expectation(pmf)
    return expectation(pmf, lambda x: (x - mu) ** 2)


def covariance_joint(joint: dict):
    """Cov[X, Y] = E[(X - mu_x)(Y - mu_y)] for a joint PMF {(x, y): p}."""
    mx = sum(x * p for (x, _), p in joint.items())
    my = sum(y * p for (_, y), p in joint.items())
    return sum((x - mx) * (y - my) * p for (x, y), p in joint.items())


def correlation_joint(joint: dict) -> float:
    """Corr[X, Y] = Cov[X, Y] / (sd_x sd_y) for a joint PMF."""
    mx = sum(x * p for (x, _), p in joint.items())
    my = sum(y * p for (_, y), p in joint.items())
    vx = sum((x - mx) ** 2 * p for (x, _), p in joint.items())
    vy = sum((y - my) ** 2 * p for (_, y), p in joint.items())
    return float(covariance_joint(joint)) / math.sqrt(float(vx) * float(vy))


def mean_vector(X: np.ndarray) -> np.ndarray:
    """Column means of an (n, d) data matrix (rows are observations)."""
    X = np.asarray(X, dtype=float)
    return X.sum(axis=0) / X.shape[0]


def covariance_matrix(X: np.ndarray, ddof: int = 1) -> np.ndarray:
    """(d, d) sample covariance of an (n, d) data matrix: Xc^T Xc / (n - ddof)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-D with rows as observations")
    n = X.shape[0]
    if n - ddof <= 0:
        raise ValueError("need more observations than ddof")
    Xc = X - mean_vector(X)
    return Xc.T @ Xc / (n - ddof)


def correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix: covariance divided by the outer product of standard deviations."""
    S = covariance_matrix(X)
    sd = np.sqrt(np.diag(S))
    return S / np.outer(sd, sd)


def naive_variance(xs: Iterable[float], ddof: int = 0) -> float:
    """One-pass 'E[X^2] - E[X]^2' formula. Numerically fragile; kept to show why."""
    n, s, s2 = 0, 0.0, 0.0
    for x in xs:
        n += 1
        s += x
        s2 += x * x
    return (s2 - s * s / n) / (n - ddof)


def welford(xs: Iterable[float], ddof: int = 0) -> tuple[float, float]:
    """One-pass, numerically stable (mean, variance) by Welford's update."""
    n, mean, m2 = 0, 0.0, 0.0
    for x in xs:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)      # uses the old and the new mean
    if n - ddof <= 0:
        raise ValueError("need more observations than ddof")
    return mean, m2 / (n - ddof)


def pairwise_variance(x: Iterable[float]) -> float:
    """Variance (1/N version) from pairwise differences: sum_ij (x_i - x_j)^2 / (2 N^2)."""
    a = np.asarray(list(x), dtype=float)
    d = a[:, None] - a[None, :]
    return float((d**2).sum() / (2 * a.size**2))


def cov_inner(x: np.ndarray, y: np.ndarray) -> float:
    """Sample covariance (1/(N-1)) as the inner product of centred data vectors."""
    xc, yc = x - x.mean(), y - y.mean()
    return float(xc @ yc / (len(x) - 1))


def total_variance_decomposition(weights, means, variances) -> tuple[float, float, float]:
    """For a finite mixture with component weights, means and variances:
    (E[Var[X|Z]], Var[E[X|Z]], Var[X]) with Var[X] = the sum of the first two."""
    w, m, v = (np.asarray(a, dtype=float) for a in (weights, means, variances))
    within = float(w @ v)
    mean = float(w @ m)
    between = float(w @ (m - mean) ** 2)
    return within, between, within + between

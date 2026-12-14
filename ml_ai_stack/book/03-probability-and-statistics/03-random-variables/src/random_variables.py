"""Chapter 3.3: random variables, PMFs, PDFs, CDFs, inverse transform sampling, the empirical CDF."""
from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction
from typing import Callable, Iterable, Sequence

import numpy as np


def pmf_of(space: Sequence, rv: Callable[[object], object]) -> dict:
    """PMF of a random variable defined on equally likely outcomes: value -> Fraction."""
    counts = Counter(rv(w) for w in space)
    n = len(space)
    return {v: Fraction(c, n) for v, c in sorted(counts.items())}


def cdf_from_pmf(pmf: dict, x: float) -> float:
    """F(x) = P(X <= x) for a discrete PMF."""
    return sum(p for v, p in pmf.items() if v <= x)


def joint_pmf(space: Sequence, rv_x: Callable, rv_y: Callable) -> dict:
    """Joint PMF {(x, y): P(X = x, Y = y)} on equally likely outcomes."""
    counts = Counter((rv_x(w), rv_y(w)) for w in space)
    n = len(space)
    return {k: Fraction(c, n) for k, c in sorted(counts.items())}


def marginal(joint: dict, axis: int) -> dict:
    """Sum rule: marginal PMF of coordinate `axis` (0 for X, 1 for Y) of a joint PMF."""
    out: dict = {}
    for key, p in joint.items():
        out[key[axis]] = out.get(key[axis], 0) + p
    return dict(sorted(out.items()))


def conditional_pmf(joint: dict, y) -> dict:
    """P(X = x | Y = y) from a joint PMF keyed by (x, y)."""
    p_y = sum(p for (_, yy), p in joint.items() if yy == y)
    if p_y == 0:
        raise ValueError("P(Y = y) = 0")
    return {x: p / p_y for (x, yy), p in joint.items() if yy == y}


def exponential_inverse_cdf(u: np.ndarray, rate: float) -> np.ndarray:
    """Quantile function of Exponential(rate): F^{-1}(u) = -ln(1 - u) / rate."""
    return -np.log1p(-np.asarray(u)) / rate


def inverse_transform_sample(inv_cdf: Callable[[np.ndarray], np.ndarray], n: int,
                             seed: int = 0) -> np.ndarray:
    """Draw n samples as inv_cdf(U) with U ~ Uniform(0, 1)."""
    rng = np.random.default_rng(seed)
    return inv_cdf(rng.random(n))


def sample_discrete(values: Sequence, probs: Sequence[float], n: int, seed: int = 0) -> np.ndarray:
    """Inverse transform for a discrete distribution: the first value whose CDF exceeds U."""
    probs = np.asarray(probs, dtype=float)
    if np.any(probs < 0) or not math.isclose(probs.sum(), 1.0, abs_tol=1e-9):
        raise ValueError("probs must be non-negative and sum to 1")
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0                       # guard against rounding just below 1
    rng = np.random.default_rng(seed)
    idx = np.searchsorted(cdf, rng.random(n), side="right")
    return np.asarray(values)[idx]


def ecdf(data: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF: sorted unique values and F_n at each, F_n(x) = #{x_i <= x} / n."""
    x = np.sort(np.asarray(list(data), dtype=float))
    if x.size == 0:
        raise ValueError("data is empty")
    values, counts = np.unique(x, return_counts=True)
    return values, np.cumsum(counts) / x.size


def ecdf_eval(data: Iterable[float], points: Iterable[float]) -> np.ndarray:
    """F_n evaluated at arbitrary points."""
    x = np.sort(np.asarray(list(data), dtype=float))
    return np.searchsorted(x, np.asarray(list(points), dtype=float), side="right") / x.size


def ks_distance(data: Iterable[float], cdf: Callable[[np.ndarray], np.ndarray]) -> float:
    """sup_x |F_n(x) - F(x)| for a continuous F (the Kolmogorov-Smirnov statistic).

    F_n jumps at each sorted point x_(i) from (i-1)/n to i/n, so the supremum is
    attained at a data point, just before or just after its jump.
    """
    x = np.sort(np.asarray(list(data), dtype=float))
    n = x.size
    f = cdf(x)
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - f), np.max(f - (i - 1) / n)))


def dkw_epsilon(n: int, alpha: float = 0.05) -> float:
    """Half-width of the DKW confidence band: P(sup |F_n - F| > eps) <= alpha."""
    return math.sqrt(math.log(2 / alpha) / (2 * n))


def histogram_density(data: Iterable[float], bins: int, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Histogram scaled so that bar areas sum to the fraction of data in [lo, hi]."""
    x = np.asarray(list(data), dtype=float)
    counts, edges = np.histogram(x, bins=bins, range=(lo, hi))
    width = edges[1] - edges[0]
    return counts / (x.size * width), edges


def density_of_monotone_transform(f_x: Callable, g_inv: Callable, g_inv_prime: Callable) -> Callable:
    """Density of Y = g(X) for monotone g: f_Y(y) = f_X(g^-1(y)) |d g^-1 / dy|."""
    return lambda y: f_x(g_inv(y)) * np.abs(g_inv_prime(y))


def density_after_affine_map(f_x: Callable, A, b) -> Callable:
    """Density of Y = A X + b for invertible A: f_Y(y) = f_X(A^-1 (y - b)) / |det A|.

    f_x takes an array whose last axis indexes the coordinates.
    """
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    Ainv, det = np.linalg.inv(A), abs(np.linalg.det(A))
    return lambda y: f_x((np.asarray(y, dtype=float) - b) @ Ainv.T) / det


def probability_integral_transform(x: np.ndarray, cdf: Callable) -> np.ndarray:
    """F(X) for X drawn from the continuous distribution with CDF F: Uniform(0, 1)."""
    return cdf(np.asarray(x, dtype=float))

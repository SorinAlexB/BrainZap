"""Drift statistics from scratch: PSI, two-sample KS, KL and Jensen-Shannon
divergence, plus generators for covariate shift, label shift and concept drift.
Chapter 14.8."""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-4


# ------------------------------------------------------------------ binning

def quantile_edges(reference: np.ndarray, bins: int = 10) -> np.ndarray:
    """Interior bin edges at the reference's quantiles (bins - 1 numbers)."""
    qs = np.linspace(0, 1, bins + 1)[1:-1]
    return np.unique(np.quantile(reference, qs))


def bin_proportions(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of x in each bin defined by interior edges; the first and last
    bins are open-ended, so no value is ever dropped."""
    idx = np.searchsorted(edges, x, side="right")
    return np.bincount(idx, minlength=len(edges) + 1) / len(x)


# ----------------------------------------------------------------------- PSI

def psi_from_proportions(p_ref: np.ndarray, p_new: np.ndarray, eps: float = EPS) -> float:
    """Population Stability Index: sum over bins of (a - e) * ln(a / e), where e
    is the reference share and a the new share. Empty bins are clipped to eps."""
    e = np.clip(np.asarray(p_ref, float), eps, None)
    a = np.clip(np.asarray(p_new, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi(reference: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """PSI of a numeric feature, with bins chosen from the reference's quantiles."""
    edges = quantile_edges(np.asarray(reference), bins)
    return psi_from_proportions(bin_proportions(reference, edges), bin_proportions(new, edges))


def psi_categorical(reference: list, new: list) -> float:
    """PSI of a categorical feature over the union of observed categories."""
    cats = sorted(set(reference) | set(new), key=str)
    p = np.array([sum(v == c for v in reference) for c in cats], float) / len(reference)
    q = np.array([sum(v == c for v in new) for c in cats], float) / len(new)
    return psi_from_proportions(p, q)


def psi_label(value: float) -> str:
    """The common rule of thumb: < 0.1 stable, 0.1 to 0.25 moderate, > 0.25 large.
    It is a convention, not a theorem."""
    return "stable" if value < 0.1 else "moderate" if value < 0.25 else "large"


# ------------------------------------------------------------------------ KS

def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: the largest vertical gap
    between the two empirical CDFs."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def kolmogorov_sf(t: float, terms: int = 100) -> float:
    """P(K > t) for the Kolmogorov distribution: 2 * sum (-1)^(k-1) exp(-2 k^2 t^2)."""
    if t <= 0:
        return 1.0
    s = sum((-1) ** (k - 1) * math.exp(-2 * k * k * t * t) for k in range(1, terms + 1))
    return float(min(1.0, max(0.0, 2 * s)))


def ks_pvalue(d: float, n: int, m: int) -> float:
    """Asymptotic p-value of the two-sample KS test: sqrt(nm/(n+m)) * D is
    compared with the Kolmogorov distribution (accurate for large n, m)."""
    return kolmogorov_sf(math.sqrt(n * m / (n + m)) * d)


# ---------------------------------------------------------------- divergences

def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) = sum p ln(p / q) in nats. Infinite if q is 0 where p is not."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    mask = p > 0
    if np.any(q[mask] == 0):
        return math.inf
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in nats: symmetric, finite, at most ln 2."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = (p + q) / 2
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


# -------------------------------------------------------- drift scenarios

def make_world(n: int, rng: np.random.Generator, *, prior: float = 0.5,
               flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A toy 2-feature binary problem where x is generated from the class.

    y ~ Bernoulli(prior); given y, feature 0 ~ N(+1, 1) if y = 1 else N(-1, 1),
    feature 1 ~ N(0, 1). Changing `prior` is label shift: p(y) moves, p(x | y)
    stays. `flip` swaps the class means: p(x | y) changes, which is concept drift."""
    y = (rng.random(n) < prior).astype(int)
    mu = np.where(y == 1, 1.0, -1.0)
    if flip:
        mu = -mu
    x = np.column_stack([mu + rng.normal(size=n), rng.normal(size=n)])
    return x, y


def make_covariate_world(n: int, rng: np.random.Generator, shift: float = 0.0
                         ) -> tuple[np.ndarray, np.ndarray]:
    """x drawn first, then y from a fixed rule p(y=1 | x) = sigmoid(2 * x0).
    `shift` moves the distribution of x0 (covariate shift) and leaves p(y | x)
    untouched."""
    x0 = rng.normal(loc=shift, size=n)
    x = np.column_stack([x0, rng.normal(size=n)])
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * x0))).astype(int)
    return x, y


def make_concept_world(n: int, rng: np.random.Generator, drift: bool = False
                       ) -> tuple[np.ndarray, np.ndarray]:
    """x ~ N(0, I) never changes; p(y=1 | x) = sigmoid(2 * x0) before, and
    sigmoid(-2 * x0) after the drift: the relationship itself reverses."""
    x = rng.normal(size=(n, 2))
    sign = -1.0 if drift else 1.0
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * sign * x[:, 0]))).astype(int)
    return x, y


def windows_with_changepoint(n_windows: int, change_at: int, size: int, rng: np.random.Generator,
                             shift: float) -> list[np.ndarray]:
    """A stream of windows of one feature ~ N(0, 1), changing to N(shift, 1)
    from window `change_at` on."""
    return [rng.normal(loc=shift if w >= change_at else 0.0, size=size) for w in range(n_windows)]


def first_alert(windows: list[np.ndarray], reference: np.ndarray, statistic, threshold: float) -> int | None:
    """Index of the first window whose statistic(reference, window) exceeds the
    threshold, or None."""
    for i, w in enumerate(windows):
        if statistic(reference, w) > threshold:
            return i
    return None

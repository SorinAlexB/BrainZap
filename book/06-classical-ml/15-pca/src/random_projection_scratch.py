"""Chapter 6.15: Johnson-Lindenstrauss dimension bound and random projections, from scratch."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import pdist


def jl_bound(n_points: int, eps: float) -> float:
    """The Johnson-Lindenstrauss bound (Dasgupta-Gupta form): 4 ln(m) / (eps^2 / 2 - eps^3 / 3)."""
    return 4 * math.log(n_points) / (eps ** 2 / 2 - eps ** 3 / 3)


def jl_min_dim(n_points: int, eps: float) -> int:
    """The bound rounded up, the smallest whole dimension that satisfies it. (scikit-learn truncates instead.)"""
    return int(math.ceil(jl_bound(n_points, eps)))


def gaussian_projection(n_features: int, d: int, seed: int = 0) -> np.ndarray:
    """n_features x d matrix with independent N(0, 1/d) entries, so E ||x R||^2 = ||x||^2."""
    return np.random.default_rng(seed).normal(0.0, 1.0 / math.sqrt(d), size=(n_features, d))


def sparse_projection(n_features: int, d: int, density: float | None = None, seed: int = 0) -> np.ndarray:
    """Sparse projection (Achlioptas 2003; Li, Hastie and Church 2006).

    Each entry is 0 with probability 1 - density and +-sqrt(1 / (density d)) otherwise (signs equally likely).
    density = 1/3 is Achlioptas' choice; the default 1 / sqrt(n_features) is Li's very sparse one.
    """
    if density is None:
        density = 1.0 / math.sqrt(n_features)
    rng = np.random.default_rng(seed)
    nonzero = rng.random((n_features, d)) < density
    sign = rng.choice([-1.0, 1.0], size=(n_features, d))
    return nonzero * sign * math.sqrt(1.0 / (density * d))


def distance_ratios(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Pairwise distance after projection divided by the distance before, for every pair of rows."""
    return pdist(Z) / pdist(X)


def fraction_within(ratios: np.ndarray, eps: float) -> float:
    """Share of pairs whose distance changed by a factor inside [1 - eps, 1 + eps]."""
    return float(np.mean((ratios >= 1 - eps) & (ratios <= 1 + eps)))

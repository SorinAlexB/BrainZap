"""Shattering, growth functions and VC generalization bounds, checked by brute force.

Three classes are supported:
- "threshold": h_t(x) = 1[x >= t] on the real line,
- "interval":  h_{a,b}(x) = 1[a <= x <= b] on the real line,
- "halfplane": h_{w,b}(x) = 1[w . x + b >= 0] in the plane.
A labelling is realizable when some member of the class produces it.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.optimize import linprog


def threshold_realizable(x: np.ndarray, y: np.ndarray) -> bool:
    """Labels sorted by x must look like 0...0 1...1 (ties must share a label)."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    if np.any(ys == 1):
        t = xs[ys == 1].min()
        return bool(np.all(ys[xs >= t] == 1) and np.all(ys[xs < t] == 0))
    return True


def interval_realizable(x: np.ndarray, y: np.ndarray) -> bool:
    """The positives must be exactly the points inside [min positive, max positive]."""
    if not np.any(y == 1):
        return True
    a, b = x[y == 1].min(), x[y == 1].max()
    return bool(np.all(y[(x >= a) & (x <= b)] == 1))


def halfplane_realizable(X: np.ndarray, y: np.ndarray) -> bool:
    """Linear separability of {y = 1} from {y = 0}: an LP feasibility problem.

    Find (w, b) with s_i (w . x_i + b) >= 1, where s_i = +1 if y_i = 1 else -1.
    Any strictly separating (w, b) can be rescaled to satisfy this, so the LP is
    feasible exactly when the labelling is realizable (with w = 0 allowed, the
    all-0 and all-1 labellings are always feasible).
    """
    X = np.atleast_2d(X)
    s = np.where(y == 1, 1.0, -1.0)
    A = -s[:, None] * np.hstack([X, np.ones((len(X), 1))])
    res = linprog(np.zeros(X.shape[1] + 1), A_ub=A, b_ub=-np.ones(len(X)),
                  bounds=[(None, None)] * (X.shape[1] + 1), method="highs")
    return res.status == 0


REALIZABLE = {"threshold": threshold_realizable, "interval": interval_realizable,
              "halfplane": halfplane_realizable}


def realizable_labelings(points: np.ndarray, cls: str) -> list[tuple[int, ...]]:
    """Every labelling of `points` that some hypothesis in `cls` produces."""
    check = REALIZABLE[cls]
    pts = np.asarray(points, dtype=float)
    out = []
    for labels in itertools.product((0, 1), repeat=len(pts)):
        if check(pts, np.array(labels)):
            out.append(labels)
    return out


def is_shattered(points: np.ndarray, cls: str) -> bool:
    """True when all 2^m labellings of the m points are realizable."""
    return len(realizable_labelings(points, cls)) == 2 ** len(points)


def growth_formula(m: int, cls: str) -> int:
    """Growth function tau_H(m): the most labellings of m points the class can realize.

    For half-planes the maximum is reached by points in general position
    (no three collinear), Cover (1965).
    """
    if cls == "threshold":
        return m + 1
    if cls == "interval":
        return m * (m + 1) // 2 + 1
    if cls == "halfplane":
        return m * (m - 1) + 2 if m >= 1 else 1
    raise ValueError(cls)


def sauer_bound(m: int, d: int) -> int:
    """Sauer-Shelah: tau_H(m) <= sum_{i=0}^{d} C(m, i)."""
    return sum(math.comb(m, i) for i in range(min(d, m) + 1))


def vc_generalization_bound(m: int, d: int, delta: float) -> float:
    """sqrt(2 d ln(e m / d) / m) + sqrt(ln(1/delta) / (2 m)), valid for m >= d >= 1.

    With probability >= 1 - delta, L_D(h) <= L_S(h) + this, for every h in H at once
    (Mohri, Rostamizadeh, Talwalkar 2018, chapter 3).
    """
    if not 1 <= d <= m:
        raise ValueError("need 1 <= d <= m")
    return math.sqrt(2 * d * math.log(math.e * m / d) / m) + math.sqrt(math.log(1 / delta) / (2 * m))


def sup_gap_thresholds(x: np.ndarray, t_star: float) -> float:
    """Exact sup over all real t of L_D(h_t) - L_S(h_t) for x ~ U[0, 1], target h_{t_star}.

    For t > t_star, h_t errs on [t_star, t): the gap (t - t_star) - #{x in [t_star, t)}/m
    grows between sample points, so its sup is reached as t moves up to a sample
    point or to 1. The left side is symmetric with (t, t_star].
    """
    m = len(x)
    xs = np.sort(x)
    best = 0.0
    right = xs[xs > t_star]
    cand = np.concatenate([right, [1.0]])
    counts = np.arange(len(cand))                     # points in [t_star, cand_j)
    counts = counts + np.sum(xs == t_star)
    best = max(best, float(np.max((cand - t_star) - counts / m)))
    left = xs[xs < t_star][::-1]                       # nearest first
    cand = np.concatenate([left, [0.0]])
    counts = np.arange(len(cand))                     # points in (cand_j, t_star)
    best = max(best, float(np.max((t_star - cand) - counts / m)))
    return best

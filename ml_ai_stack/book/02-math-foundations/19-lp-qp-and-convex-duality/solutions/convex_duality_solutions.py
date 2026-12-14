"""Reference solutions for the chapter 2.19 exercises.

Exercise 1. Rows of [[3, 1, 4], [2, 5, 0]]: column minima are 2, 1, 0, so max_y min_x = 2; row
maxima are 4 and 5, so min_x max_y = 4. 2 < 4: no saddle point, and the gap is the price of
moving first.

Exercise 2. Minimize x1 + 2 x2 s.t. -x1 - x2 <= -2, -x1 <= 0, -x2 <= 0. The optimum is
x = (2, 0) with value 2. The dual is max 2 l1 s.t. -l1 - l2 = -1, -l1 - l3 = -2, l >= 0 (in the
-b^T lam form), with l = (1, 0, 1); complementary slackness: l1 and l3 are positive and their
constraints are tight (x1 + x2 = 2, x2 = 0), while the constraint x1 >= 0 is slack.

Exercise 3. sup_x (s x - |x|): for |s| <= 1 it is 0 (at x = 0), otherwise unbounded. For
f = x^4 / 4 the supremum is at s = x^3, x = s^(1/3), giving s^(4/3) - s^(4/3) / 4 = (3/4) s^(4/3).

Exercise 4. L(x, l) = 1/2 |x - v|^2 + l (a.x - c). Stationarity gives x = v - l a, so the dual
function is q(l) = l (a.v - c) - l^2 |a|^2 / 2. It is maximized over l >= 0 at
l = max(0, (a.v - c) / |a|^2).

Exercise 5. For f = min((x-1)^2, (x+1)^2) the convex envelope is 0 on [-1, 1] and equals f for
|x| >= 1. Between the two zeros of f any convex function below f must lie below the chord joining
them, which is the flat line at 0; f** is the largest convex function below f, so it is that line.
"""
from __future__ import annotations

import numpy as np

from convex_duality import biconjugate_grid, lp_dual, lp_primal, minimax_gap


def has_saddle_point(Phi: np.ndarray) -> bool:
    low, high = minimax_gap(Phi)
    return bool(np.isclose(low, high))


def small_lp_duality():
    c = np.array([1.0, 2.0])
    A = np.array([[-1.0, -1.0], [-1.0, 0.0], [0.0, -1.0]])
    b = np.array([-2.0, 0.0, 0.0])
    x, p = lp_primal(c, A, b)
    lam, d = lp_dual(c, A, b)
    return x, lam, p, d


def quartic_conjugate(s):
    s = np.asarray(s, dtype=float)
    return 0.75 * np.abs(s) ** (4.0 / 3.0)


def project_halfspace(v, a, c):
    v, a = np.asarray(v, dtype=float), np.asarray(a, dtype=float)
    lam = max(0.0, (a @ v - c) / (a @ a))
    return v - lam * a


def convex_envelope(f, grid, s_max: float = 60.0, n_s: int = 12001):
    return biconjugate_grid(f, grid, np.linspace(-s_max, s_max, n_s))

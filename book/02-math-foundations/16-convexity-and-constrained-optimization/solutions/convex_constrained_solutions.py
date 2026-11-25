"""Reference solutions for the chapter 2.16 exercises.

Exercise 1. (a) convex: sum of convex functions (e^x'' > 0, (x^2)'' = 2).
  (b) not convex: (log x)'' = -1/x^2 < 0, it is concave. (c) convex: sum of a norm and a
  maximum of two linear functions. (d) not convex on R: (x^3)'' = 6x < 0 for x < 0.
  (e) convex: a norm of an affine function of x. (f) not convex: the Hessian
  [[0, 1], [1, 0]] has eigenvalues +1 and -1 (a saddle).

Exercise 2. L = -xy + lam (2x + 2y - 20). dL/dx = -y + 2 lam = 0, dL/dy = -x + 2 lam = 0,
  so x = y = 2 lam, and 8 lam = 20 gives lam = 2.5, x = y = 5, area 25. With perimeter P
  the best area is (P/4)^2, whose derivative at P = 20 is 2.5 = lam: each extra unit of
  fence buys about 2.5 units of area.

Exercise 3. L = x^T A x - lam (x^T x - 1). Stationarity: 2 A x = 2 lam x, so x is a unit
  eigenvector and x^T A x = lam x^T x = lam. The largest value is the top eigenvalue.

Exercise 4. Constraints g1 = x + y - c <= 0 and g2 = -x <= 0. Stationarity:
  2(x - 2) + mu1 - mu2 = 0 and 2(y - 1) + mu1 = 0. Try the cases in order:
  none active -> (2, 1), valid if 3 <= c (c = 4: mu = 0, 0).
  only g1 active -> x = y + 1, x = (c + 1)/2, y = (c - 1)/2, mu1 = 3 - c; valid if x >= 0 and
  mu1 >= 0, i.e. -1 <= c <= 3 (c = 2: (1.5, 0.5), mu1 = 1).
  both active -> x = 0, y = c, mu1 = 2(1 - c), mu2 = mu1 - 4 = -2 - 2c; valid when c <= -1
  (c = -2: (0, -2), mu1 = 6, mu2 = 2).

Exercise 5. L = 0.5 |x - v|^2 + lam (sum x - 1) - sum mu_i x_i. Stationarity:
  x_i - v_i + lam - mu_i = 0. If x_i > 0 then mu_i = 0 and x_i = v_i - lam. If x_i = 0 then
  mu_i = lam - v_i >= 0, i.e. v_i <= lam. Both cases are x_i = max(v_i - tau, 0) with
  tau = lam. Sort v in decreasing order u_1 >= u_2 >= ...; the positive entries are the
  largest rho values, where rho is the largest j with u_j - (u_1 + ... + u_j - 1)/j > 0,
  and tau = (u_1 + ... + u_rho - 1)/rho makes the result sum to 1.
"""
from __future__ import annotations

import numpy as np


def convexity_answers() -> dict:
    return {"a": True, "b": False, "c": True, "d": False, "e": True, "f": False}


def fence() -> tuple[float, float, float]:
    lam = 20 / 8
    return 2 * lam, 2 * lam, lam


def max_quadratic_on_sphere(A) -> tuple[np.ndarray, float]:
    w, V = np.linalg.eigh(np.asarray(A, dtype=float))
    return V[:, -1], float(w[-1])


def kkt_solve(c: float) -> tuple[float, float, float, float]:
    """Minimize (x-2)^2 + (y-1)^2 s.t. x + y <= c, x >= 0. Returns (x, y, mu1, mu2)."""
    if 3 <= c:
        return 2.0, 1.0, 0.0, 0.0
    if -1 <= c:
        return (c + 1) / 2, (c - 1) / 2, 3 - c, 0.0
    return 0.0, float(c), 2 * (1 - c), -2 - 2 * c


def project_simplex(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    j = np.arange(1, v.size + 1)
    rho = j[u - (css - 1) / j > 0][-1]
    tau = (css[rho - 1] - 1) / rho
    return np.maximum(v - tau, 0.0)

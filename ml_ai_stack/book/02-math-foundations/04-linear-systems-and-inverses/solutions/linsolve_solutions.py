"""Reference solutions for the chapter 2.4 exercises.

Exercise 1. Column 1: the largest |entry| is 2 (row 2), swap R1 and R2:
  [2 1 3 | 13], [1 1 1 | 6], [1 3 2 | 13].
  Multipliers 1/2 and 1/2: R2 <- R2 - R1/2 = [0 0.5 -0.5 | -0.5],
  R3 <- R3 - R1/2 = [0 2.5 0.5 | 6.5].
Column 2: |2.5| > |0.5|, swap R2 and R3. Multiplier 0.5/2.5 = 0.2:
  R3 <- R3 - 0.2 R2 = [0 0 -0.6 | -1.8].
Back substitution: z = 3, y = (6.5 - 0.5*3)/2.5 = 2, x = (13 - 2 - 9)/2 = 1.
det A = (+1, two swaps) * 2 * 2.5 * (-0.6) = -3.

Exercise 4. Without pivoting the multiplier is 1/eps and row 2 becomes
(1 - 1/eps) y = 2 - 1/eps. Rounding the right side and the coefficient each makes
an error of about machine epsilon times 1/eps in relative terms, so y is off by
roughly u, and x = (1 - y)/eps divides that error by eps: an error of about
u/eps. It reaches order 1 once eps is near u = 2.2e-16, and is already visible
(of order 1e-8) at eps = 1e-8.

Exercise 5. A' x' = (A + u v^T)(x - c z) with c = v^T x / (1 + v^T z)
= A x + u (v^T x) - c (A z + u (v^T z)) = b + u (v^T x) - c u (1 + v^T z)
= b + u (v^T x) - u (v^T x) = b. It needs 1 + v^T z != 0, which is exactly the
condition for A' to be invertible.
"""
from __future__ import annotations

from typing import Sequence

from linsolve_scratch import gaussian_elimination, lu_solve


def classify_2x2(A: Sequence[Sequence[float]], b: Sequence[float], tol: float = 1e-12) -> str:
    """'unique', 'none' or 'infinite' solutions of a 2x2 system."""
    (a11, a12), (a21, a22) = A
    det = a11 * a22 - a12 * a21
    if abs(det) > tol:
        return "unique"
    rows = [(a11, a12, b[0]), (a21, a22, b[1])]
    # Each zero row of A must have a zero right-hand side.
    for r1, r2, rhs in rows:
        if abs(r1) <= tol and abs(r2) <= tol and abs(rhs) > tol:
            return "none"
    # Rows are parallel; the system is consistent if [row | b] are parallel too.
    # Check every 2x2 minor of the augmented matrix [A | b].
    minors = [a11 * b[1] - a21 * b[0], a12 * b[1] - a22 * b[0]]
    return "infinite" if all(abs(m) <= tol for m in minors) else "none"


def solve_tridiagonal(lower: Sequence[float], diag: Sequence[float],
                      upper: Sequence[float], b: Sequence[float]) -> list[float]:
    """Thomas algorithm. lower[i] is A[i+1][i], upper[i] is A[i][i+1]; O(n)."""
    n = len(diag)
    if len(lower) != n - 1 or len(upper) != n - 1 or len(b) != n:
        raise ValueError("need len(diag) = n, len(lower) = len(upper) = n - 1, len(b) = n")
    d = [float(v) for v in diag]
    rhs = [float(v) for v in b]
    for i in range(1, n):
        if d[i - 1] == 0:
            raise ZeroDivisionError("zero pivot; this method needs a nonsingular, well-ordered system")
        m = lower[i - 1] / d[i - 1]
        d[i] -= m * upper[i - 1]
        rhs[i] -= m * rhs[i - 1]
    x = [0.0] * n
    x[-1] = rhs[-1] / d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (rhs[i] - upper[i] * x[i + 1]) / d[i]
    return x


def pivot_error_experiment(eps_list: Sequence[float]) -> tuple[list[float], list[float]]:
    """|x1 error| without and with pivoting for [[eps, 1], [1, 1]] x = [1, 2]."""
    no_piv, piv = [], []
    for eps in eps_list:
        exact = 1.0 / (1.0 - eps)
        x_no = gaussian_elimination([[eps, 1.0], [1.0, 1.0]], [1.0, 2.0], pivoting=False, tol=0.0)
        x_yes = gaussian_elimination([[eps, 1.0], [1.0, 1.0]], [1.0, 2.0], pivoting=True)
        no_piv.append(abs(x_no[0] - exact))
        piv.append(abs(x_yes[0] - exact))
    return no_piv, piv


def sherman_morrison_solve(perm, L, U, b: Sequence[float], u: Sequence[float],
                           v: Sequence[float]) -> list[float]:
    """Solve (A + u v^T) x = b given an LU factorization of A."""
    x = lu_solve(perm, L, U, b)
    z = lu_solve(perm, L, U, u)
    denom = 1.0 + sum(vi * zi for vi, zi in zip(v, z))
    if abs(denom) < 1e-14:
        raise ValueError("A + u v^T is singular")
    c = sum(vi * xi for vi, xi in zip(v, x)) / denom
    return [xi - c * zi for xi, zi in zip(x, z)]

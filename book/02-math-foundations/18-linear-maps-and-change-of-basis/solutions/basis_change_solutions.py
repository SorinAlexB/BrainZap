"""Reference solutions for the chapter 2.18 exercises.

Exercise 1. (a) [[1,2],[2,4]] has rank 1 < 2 columns and < 2 rows: neither (the columns are
dependent, so the kernel is nonzero; the image is a line). (b) 2x3 of rank 2: surjective but
not injective, because 3 columns cannot be independent in R^2. (c) 3x2 of rank 2: injective but
not surjective, because the image is a plane inside R^3. (d) a permutation: bijective.

Exercise 2. The matrix is n x (n+1) with entries (j) on the superdiagonal. Its rank is n
(surjective onto polynomials of degree <= n-1), the nullity is 1, and the kernel is the constants.

Exercise 4. S^-1 I S = I for every invertible S, so the only matrix similar to the identity is the
identity itself, and the shear is not the identity.

Exercise 5. With A = U diag(sigma) V^T: take the first r columns of S to be v_i / sigma_i and the
rest to be the remaining columns of V (a basis of the null space); take T = U. Then A s_i = u_i
for i <= r and A s_i = 0 otherwise, so T^-1 A S is [[I_r, 0], [0, 0]].

Exercise 6. x = Ax + b gives (I - A)x = b. If rho(A) < 1 the iteration x_{k+1} = A x_k + b is a
stationary iteration with C = A, so it converges to the fixed point from any start.
"""
from __future__ import annotations

import numpy as np

from basis_change import classify_map


def classify_exercise() -> dict[str, tuple[bool, bool]]:
    mats = {"a": [[1, 2], [2, 4]], "b": [[1, 0, 0], [0, 1, 0]], "c": [[1, 0], [0, 1], [1, 1]], "d": [[0, 1], [1, 0]]}
    out = {}
    for k, M in mats.items():
        c = classify_map(np.array(M, dtype=float))
        out[k] = (c["injective"], c["surjective"])
    return out


def derivative_matrix(n: int) -> np.ndarray:
    """d/dx from degree <= n to degree <= n-1, monomial bases: entry (j-1, j) = j."""
    D = np.zeros((n, n + 1))
    for j in range(1, n + 1):
        D[j - 1, j] = j
    return D


def reflection_matrix(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    u = u / np.linalg.norm(u)
    S = np.column_stack([u, [-u[1], u[0]]])
    return S @ np.diag([1.0, -1.0]) @ np.linalg.inv(S)


def maybe_similar(A: np.ndarray, B: np.ndarray, tol: float = 1e-8) -> bool:
    """Necessary conditions: equal characteristic polynomials and equal ranks."""
    same_poly = np.allclose(np.poly(A), np.poly(B), atol=tol)
    return bool(same_poly and np.linalg.matrix_rank(A) == np.linalg.matrix_rank(B))


def rank_normal_form_bases(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Return (S, T) with T^-1 A S = [[I_r, 0], [0, 0]]."""
    U, s, Vt = np.linalg.svd(A)
    r = int(np.sum(s > tol * max(s.max(), 1.0)))
    S = Vt.T.copy()
    S[:, :r] = S[:, :r] / s[:r]
    return S, U


def affine_fixed_point(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.solve(np.eye(len(b)) - A, b)

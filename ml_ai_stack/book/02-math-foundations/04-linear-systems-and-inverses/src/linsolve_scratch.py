"""Gaussian elimination, LU and inverses from chapter 2.4 (Linear systems and inverses)."""
from __future__ import annotations

from typing import Sequence

Matrix = list[list[float]]


class SingularMatrixError(ValueError):
    """Raised when elimination finds no usable pivot."""


def _copy(A: Sequence[Sequence[float]]) -> Matrix:
    n = len(A)
    if any(len(row) != n for row in A):
        raise ValueError("need a square matrix")
    return [[float(v) for v in row] for row in A]


def back_substitution(U: Sequence[Sequence[float]], c: Sequence[float]) -> list[float]:
    """Solve U x = c for upper-triangular U, from the last row up."""
    n = len(U)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        if U[i][i] == 0:
            raise SingularMatrixError(f"zero on the diagonal at row {i}")
        s = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (c[i] - s) / U[i][i]
    return x


def forward_substitution(L: Sequence[Sequence[float]], c: Sequence[float]) -> list[float]:
    """Solve L y = c for lower-triangular L, from the first row down."""
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        if L[i][i] == 0:
            raise SingularMatrixError(f"zero on the diagonal at row {i}")
        s = sum(L[i][j] * y[j] for j in range(i))
        y[i] = (c[i] - s) / L[i][i]
    return y


def gaussian_elimination(A: Sequence[Sequence[float]], b: Sequence[float],
                         pivoting: bool = True, tol: float = 1e-12) -> list[float]:
    """Solve A x = b. With pivoting, each step uses the row with the largest |pivot|."""
    M = _copy(A)
    rhs = [float(v) for v in b]
    n = len(M)
    if len(rhs) != n:
        raise ValueError("b must have one entry per row of A")
    scale = max((abs(v) for row in M for v in row), default=0.0) or 1.0
    for k in range(n):
        if pivoting:
            p = max(range(k, n), key=lambda i: abs(M[i][k]))
            if p != k:
                M[k], M[p] = M[p], M[k]
                rhs[k], rhs[p] = rhs[p], rhs[k]
        if abs(M[k][k]) <= tol * scale:
            raise SingularMatrixError(f"no usable pivot in column {k}")
        for i in range(k + 1, n):
            factor = M[i][k] / M[k][k]
            M[i][k] = 0.0
            for j in range(k + 1, n):
                M[i][j] -= factor * M[k][j]
            rhs[i] -= factor * rhs[k]
    return back_substitution(M, rhs)


def lu_decompose(A: Sequence[Sequence[float]], tol: float = 1e-12) -> tuple[list[int], Matrix, Matrix]:
    """Return (perm, L, U) with partial pivoting, so that A[perm[i]] = (L U)[i]."""
    U = _copy(A)
    n = len(U)
    L = [[0.0] * n for _ in range(n)]
    perm = list(range(n))
    scale = max((abs(v) for row in U for v in row), default=0.0) or 1.0
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(U[i][k]))
        if abs(U[p][k]) <= tol * scale:
            raise SingularMatrixError(f"no usable pivot in column {k}")
        if p != k:
            U[k], U[p] = U[p], U[k]
            L[k], L[p] = L[p], L[k]
            perm[k], perm[p] = perm[p], perm[k]
        for i in range(k + 1, n):
            factor = U[i][k] / U[k][k]
            L[i][k] = factor
            U[i][k] = 0.0
            for j in range(k + 1, n):
                U[i][j] -= factor * U[k][j]
    for i in range(n):
        L[i][i] = 1.0
    return perm, L, U


def lu_solve(perm: Sequence[int], L: Sequence[Sequence[float]], U: Sequence[Sequence[float]],
             b: Sequence[float]) -> list[float]:
    """Solve A x = b from a factorization A[perm] = L U: two triangular solves."""
    y = forward_substitution(L, [b[i] for i in perm])
    return back_substitution(U, y)


def determinant(A: Sequence[Sequence[float]]) -> float:
    """Product of the pivots, times -1 for each row swap. 0.0 for a singular matrix."""
    try:
        perm, _, U = lu_decompose(A, tol=0.0)
    except SingularMatrixError:
        return 0.0
    sign, seen = 1.0, list(perm)
    for i in range(len(seen)):          # parity of the permutation: count swaps to sort it
        while seen[i] != i:
            j = seen[i]
            seen[i], seen[j] = seen[j], seen[i]
            sign = -sign
    d = sign
    for i in range(len(U)):
        d *= U[i][i]
    return d


def inverse(A: Sequence[Sequence[float]], tol: float = 1e-12) -> Matrix:
    """Gauss-Jordan elimination on [A | I] with partial pivoting; returns A^-1."""
    M = _copy(A)
    n = len(M)
    aug = [M[i] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    scale = max((abs(v) for row in M for v in row), default=0.0) or 1.0
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(aug[i][k]))
        if abs(aug[p][k]) <= tol * scale:
            raise SingularMatrixError(f"matrix is singular (column {k})")
        aug[k], aug[p] = aug[p], aug[k]
        pivot = aug[k][k]
        aug[k] = [v / pivot for v in aug[k]]
        for i in range(n):
            if i != k and aug[i][k] != 0.0:
                factor = aug[i][k]
                aug[i] = [vi - factor * vk for vi, vk in zip(aug[i], aug[k])]
    return [row[n:] for row in aug]


def split_matrices(A, method: str):
    """Return (M, N) with A = M - N for the Jacobi ('jacobi') or Gauss-Seidel ('gs') splitting."""
    import numpy as np
    A = np.asarray(A, dtype=float)
    M = np.diag(np.diag(A)) if method == "jacobi" else np.tril(A)
    return M, M - A


def iteration_matrix(A, method: str):
    """C = M^-1 N, so that x_{k+1} = C x_k + M^-1 b."""
    import numpy as np
    M, N = split_matrices(A, method)
    return np.linalg.solve(M, N)


def spectral_radius(C) -> float:
    """Largest |eigenvalue| of a square matrix."""
    import numpy as np
    return float(np.max(np.abs(np.linalg.eigvals(C))))


def jacobi(A, b, iters: int, x0=None):
    """Jacobi iterations: every new entry uses only the old vector. Returns (x, residual norms)."""
    import numpy as np
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    x = np.zeros(len(b)) if x0 is None else np.array(x0, dtype=float)
    d = np.diag(A)
    hist = [float(np.linalg.norm(b - A @ x))]
    for _ in range(iters):
        x = (b - (A @ x - d * x)) / d
        hist.append(float(np.linalg.norm(b - A @ x)))
    return x, hist


def gauss_seidel(A, b, iters: int, x0=None):
    """Gauss-Seidel sweeps: each new entry immediately uses the entries already updated."""
    import numpy as np
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    x = np.zeros(len(b)) if x0 is None else np.array(x0, dtype=float)
    n = len(b)
    hist = [float(np.linalg.norm(b - A @ x))]
    for _ in range(iters):
        for i in range(n):
            x[i] = (b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
        hist.append(float(np.linalg.norm(b - A @ x)))
    return x, hist

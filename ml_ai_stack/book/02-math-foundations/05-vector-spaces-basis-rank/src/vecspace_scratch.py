"""Row reduction, rank and null spaces from chapter 2.5 (Vector spaces, basis, and rank)."""
from __future__ import annotations

from typing import Sequence

Matrix = list[list[float]]


def rref(A: Sequence[Sequence[float]], tol: float = 1e-10) -> tuple[Matrix, list[int]]:
    """Reduced row echelon form with partial pivoting. Returns (R, pivot columns).

    Entries with absolute value below tol * (largest |entry| of A) count as zero.
    """
    R = [[float(v) for v in row] for row in A]
    m = len(R)
    n = len(R[0]) if m else 0
    scale = max((abs(v) for row in R for v in row), default=0.0) or 1.0
    pivots: list[int] = []
    r = 0
    for c in range(n):
        if r == m:
            break
        p = max(range(r, m), key=lambda i: abs(R[i][c]))
        if abs(R[p][c]) <= tol * scale:
            for i in range(r, m):
                R[i][c] = 0.0            # treat the whole column below r as zero
            continue
        R[r], R[p] = R[p], R[r]
        piv = R[r][c]
        R[r] = [v / piv for v in R[r]]
        for i in range(m):
            if i != r and R[i][c] != 0.0:
                f = R[i][c]
                R[i] = [vi - f * vr for vi, vr in zip(R[i], R[r])]
        pivots.append(c)
        r += 1
    return R, pivots


def rank(A: Sequence[Sequence[float]], tol: float = 1e-10) -> int:
    """Number of pivots = dimension of the column space."""
    return len(rref(A, tol)[1])


def null_space(A: Sequence[Sequence[float]], tol: float = 1e-10) -> Matrix:
    """A basis of {x : A x = 0}, one vector per free column, as a list of vectors."""
    R, pivots = rref(A, tol)
    n = len(A[0])
    free = [j for j in range(n) if j not in pivots]
    basis = []
    for f in free:
        x = [0.0] * n
        x[f] = 1.0
        for row, pc in enumerate(pivots):
            x[pc] = -R[row][f] + 0.0     # + 0.0 turns -0.0 into 0.0
        basis.append(x)
    return basis


def column_space_basis(A: Sequence[Sequence[float]], tol: float = 1e-10) -> Matrix:
    """The pivot columns of A itself (not of R): a basis of the column space."""
    _, pivots = rref(A, tol)
    return [[row[j] for row in A] for j in pivots]


def is_independent(vectors: Sequence[Sequence[float]], tol: float = 1e-10) -> bool:
    """True if no vector is a combination of the others (rank = count)."""
    if not vectors:
        return True
    cols = [list(col) for col in zip(*vectors)]   # vectors become the columns
    return rank(cols, tol) == len(vectors)


def coordinates(basis: Sequence[Sequence[float]], x: Sequence[float], tol: float = 1e-10) -> list[float]:
    """Coefficients c with sum_j c_j * basis[j] = x, for a basis of R^n."""
    n = len(x)
    if len(basis) != n or not is_independent(basis, tol):
        raise ValueError("need n linearly independent vectors in R^n")
    aug = [[basis[j][i] for j in range(n)] + [x[i]] for i in range(n)]
    R, _ = rref(aug, tol)
    return [R[i][n] for i in range(n)]


def null_space_minus_one(R: Sequence[Sequence[float]], pivots: Sequence[int]) -> Matrix:
    """Null-space basis from an RREF with the "minus-1 trick".

    Pad R to an n x n matrix by putting the pivot row of pivot column j in row j and a row
    with -1 on the diagonal for every free column j. The columns that hold a -1 are a basis.
    """
    n = len(R[0])
    P = [[0.0] * n for _ in range(n)]
    for row, pc in enumerate(pivots):
        P[pc] = [float(v) for v in R[row]]
    free = [j for j in range(n) if j not in pivots]
    for j in free:
        P[j][j] = -1.0
    return [[P[i][j] + 0.0 for i in range(n)] for j in free]


def affine_parametrize(A: Sequence[Sequence[float]], b: Sequence[float],
                       tol: float = 1e-10) -> tuple[list[float], Matrix]:
    """All solutions of A x = b are x_p + (any combination of the returned null-space basis)."""
    aug = [list(row) + [bi] for row, bi in zip(A, b)]
    R, pivots = rref(aug, tol)
    n = len(A[0])
    if n in pivots:
        raise ValueError("A x = b has no solution")
    x_p = [0.0] * n
    for row, pc in enumerate(pivots):
        x_p[pc] = R[row][n] + 0.0
    return x_p, null_space(A, tol)


def group_axioms(elements: Sequence, op) -> dict[str, bool]:
    """Brute-force check of the group axioms for a finite set and a binary operation."""
    closure = all(op(a, b) in elements for a in elements for b in elements)
    assoc = all(op(op(a, b), c) == op(a, op(b, c)) for a in elements for b in elements for c in elements)
    neutral = [e for e in elements if all(op(e, a) == a and op(a, e) == a for a in elements)]
    identity = len(neutral) == 1
    inverses = identity and all(any(op(a, b) == neutral[0] and op(b, a) == neutral[0] for b in elements)
                                for a in elements)
    abelian = all(op(a, b) == op(b, a) for a in elements for b in elements)
    return {"closure": closure, "associative": assoc, "neutral element": identity,
            "inverses": inverses, "abelian": abelian}

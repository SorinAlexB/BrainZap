"""Reference solutions for the chapter 2.3 exercises.

Exercise 1. AB is 2x2: [[1*3 + 0*2 + 2*1, 1*1 + 0 + 0], [-3 + 6 + 1, -1 + 3 + 0]]
= [[5, 1], [4, 2]]. BA is 3x3: [[2, 3, 7], [1, 3, 5], [1, 0, 2]].
PQ: 4x3. QP: undefined (3x3 times 4x3, inner 3 vs 4). Pv: length 4.
v^T P: undefined (1x3 times 4x3). v^T Q v: 1x1, a number.

Exercise 2. Reflect @ Rot90 = [[1, 0], [0, -1]] @ [[0, -1], [1, 0]] = [[0, -1], [-1, 0]].
Tracking: e1 -> (0, 1) -> (0, -1); e2 -> (-1, 0) -> (-1, 0). The columns are
(0, -1) and (-1, 0), the same matrix. It is the reflection across the line
y = -x, and its determinant is 0*0 - (-1)(-1) = -1 (area kept, orientation flipped).

Exercise 4. tr(AB) = sum_i (AB)_ii = sum_i sum_k A_ik B_ki and
tr(BA) = sum_k (BA)_kk = sum_k sum_i B_ki A_ik: the same terms in a different order.

Exercise 5. (AB)C: AB costs 1000*10*1000 = 10^7 and gives 1000x1000, then times C
costs 1000*1000*10 = 10^7: total 2 * 10^7. A(BC): BC costs 10*1000*10 = 10^5 and
gives 10x10, then A times it costs 1000*10*10 = 10^5: total 2 * 10^5, 100x cheaper.
Backprop computes g^T J_L J_(L-1) ... J_1 with g^T a 1 x n row. Multiplying from
the left keeps every intermediate a row vector (vector-matrix products), while
multiplying the Jacobians together first would form large matrix-matrix products.
"""
from __future__ import annotations

from typing import Sequence

from matrices_scratch import Matrix, identity, matmul, shape


def matpow(A: Sequence[Sequence[float]], k: int) -> Matrix:
    """A**k by repeated squaring: O(log k) matrix products."""
    m, n = shape(A)
    if m != n:
        raise ValueError("matrix powers need a square matrix")
    if k < 0:
        raise ValueError("k must be >= 0")
    result = identity(n)
    base = [list(row) for row in A]
    while k > 0:
        if k & 1:
            result = matmul(result, base)
        base = matmul(base, base)
        k >>= 1
    return result


def fibonacci(k: int) -> int:
    """Fib(0) = 0, Fib(1) = 1, ..., using [[1, 1], [1, 0]]**k."""
    return int(matpow([[1, 1], [1, 0]], k)[0][1])


def trace(A: Sequence[Sequence[float]]) -> float:
    """Sum of the diagonal of a square matrix."""
    m, n = shape(A)
    if m != n:
        raise ValueError("trace needs a square matrix")
    return sum(A[i][i] for i in range(n))


def chain_cost(dims: Sequence[int], order: str) -> int:
    """Multiplications for A(d0 x d1) B(d1 x d2) C(d2 x d3) in the given order."""
    d0, d1, d2, d3 = dims
    if order == "left":            # (AB)C
        return d0 * d1 * d2 + d0 * d2 * d3
    if order == "right":           # A(BC)
        return d1 * d2 * d3 + d0 * d1 * d3
    raise ValueError("order must be 'left' or 'right'")


def best_order(dims: Sequence[int]) -> str:
    """'left' or 'right', whichever needs fewer multiplications (ties go left)."""
    return "left" if chain_cost(dims, "left") <= chain_cost(dims, "right") else "right"

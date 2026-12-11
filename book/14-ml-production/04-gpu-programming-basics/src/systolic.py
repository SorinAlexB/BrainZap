"""A systolic-array matrix multiplier, simulated cycle by cycle (chapter 14.4, Matrix ASICs)."""
from __future__ import annotations

import numpy as np


def systolic_matmul(A: np.ndarray, B: np.ndarray):
    """Multiply two n x n matrices on an n x n grid of multiply-accumulate cells ("output stationary").

    Row i of A enters the left edge of grid row i, delayed by i cycles; column j of B enters the top edge of grid
    column j, delayed by j cycles. Every cycle each cell multiplies the two values it holds, adds the product to its
    own running sum, and passes the A value to its right neighbour and the B value to the one below. Cell (i, j)
    therefore sees the k-th pair at cycle i + j + k.

    Returns (C, cycles, multiply_accumulates, utilisation_by_cycle)."""
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    n = A.shape[0]
    assert A.shape == B.shape == (n, n), "this simulator handles one square tile"
    a_reg = np.zeros((n, n))          # the A value currently held by each cell
    b_reg = np.zeros((n, n))
    acc = np.zeros((n, n))
    cycles, macs, busy = 3 * n - 2, 0, []
    for t in range(cycles):
        # values move one cell to the right / down
        a_reg[:, 1:] = a_reg[:, :-1].copy()
        b_reg[1:, :] = b_reg[:-1, :].copy()
        # new values enter at the edges, skewed so that cell (i, j) meets pair k at cycle i + j + k
        for i in range(n):
            k = t - i
            a_reg[i, 0] = A[i, k] if 0 <= k < n else 0.0
        for j in range(n):
            k = t - j
            b_reg[0, j] = B[k, j] if 0 <= k < n else 0.0
        valid = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                k = t - i - j
                valid[i, j] = 0 <= k < n
        acc += np.where(valid, a_reg * b_reg, 0.0)
        macs += int(valid.sum())
        busy.append(int(valid.sum()))
    return acc, cycles, macs, busy


def tiled_cycles(m: int, n: int, k: int, array: int) -> int:
    """Cycles to compute an (m x k) @ (k x n) product on an array x array grid, one tile at a time, without
    overlapping tiles: each output tile of size array x array needs ceil(k / array) passes of 3*array - 2 cycles."""
    import math

    out_tiles = math.ceil(m / array) * math.ceil(n / array)
    return out_tiles * math.ceil(k / array) * (3 * array - 2)

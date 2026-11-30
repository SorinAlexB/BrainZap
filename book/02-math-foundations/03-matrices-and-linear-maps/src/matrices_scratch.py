"""Matrices as lists of rows, from chapter 2.3 (Matrices and linear maps)."""
from __future__ import annotations

import math
from typing import Sequence

Matrix = list[list[float]]


def shape(A: Sequence[Sequence[float]]) -> tuple[int, int]:
    """(rows, columns). Raises if rows have different lengths."""
    if not A:
        return (0, 0)
    n = len(A[0])
    if any(len(row) != n for row in A):
        raise ValueError("ragged matrix: rows have different lengths")
    return (len(A), n)


def identity(n: int) -> Matrix:
    """The n x n identity matrix."""
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def transpose(A: Sequence[Sequence[float]]) -> Matrix:
    """Swap rows and columns: (A^T)_ij = A_ji."""
    m, n = shape(A)
    return [[A[i][j] for i in range(m)] for j in range(n)]


def matvec_rows(A: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
    """A @ x, row view: entry i is the dot product of row i with x."""
    m, n = shape(A)
    if len(x) != n:
        raise ValueError(f"A is {m}x{n} but x has length {len(x)}")
    return [sum(A[i][j] * x[j] for j in range(n)) for i in range(m)]


def matvec_columns(A: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
    """A @ x, column view: x_1 * (column 1) + ... + x_n * (column n)."""
    m, n = shape(A)
    if len(x) != n:
        raise ValueError(f"A is {m}x{n} but x has length {len(x)}")
    out = [0.0] * m
    for j in range(n):
        for i in range(m):
            out[i] += x[j] * A[i][j]
    return out


def matmul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> Matrix:
    """A @ B with the triple loop (AB)_ij = sum_k A_ik B_kj."""
    m, k = shape(A)
    k2, n = shape(B)
    if k != k2:
        raise ValueError(f"inner dimensions differ: {m}x{k} times {k2}x{n}")
    C = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            s = 0.0
            for t in range(k):
                s += A[i][t] * B[t][j]
            C[i][j] = s
    return C


def rotation(theta: float) -> Matrix:
    """2x2 matrix rotating the plane counterclockwise by theta radians."""
    c, s = math.cos(theta), math.sin(theta)
    return [[c, -s], [s, c]]


def det2(A: Sequence[Sequence[float]]) -> float:
    """Determinant ad - bc of a 2x2 matrix: the signed area scale factor."""
    if shape(A) != (2, 2):
        raise ValueError("det2 needs a 2x2 matrix")
    (a, b), (c, d) = A
    return a * d - b * c


def polygon_area(points: Sequence[Sequence[float]]) -> float:
    """Signed area of a polygon with vertices in order (shoelace formula)."""
    s = 0.0
    for (x1, y1), (x2, y2) in zip(points, list(points[1:]) + [points[0]]):
        s += x1 * y2 - x2 * y1
    return s / 2


def rotation_3d(axis: str, theta: float) -> Matrix:
    """Rotation of space by theta radians about the x, y or z axis (right-hand rule)."""
    c, s = math.cos(theta), math.sin(theta)
    if axis == "x":
        return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
    if axis == "y":
        return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    if axis == "z":
        return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    raise ValueError("axis must be 'x', 'y' or 'z'")


def givens(n: int, i: int, j: int, theta: float) -> Matrix:
    """n x n identity, except that coordinates i and j are rotated by theta."""
    G = [[1.0 if r == c else 0.0 for c in range(n)] for r in range(n)]
    c, s = math.cos(theta), math.sin(theta)
    G[i][i], G[i][j], G[j][i], G[j][j] = c, -s, s, c
    return G


def zero_with_givens(A: Matrix, i: int, j: int, col: int) -> tuple[Matrix, Matrix]:
    """Return (G, G A) where the Givens rotation G in the (i, j) plane zeroes A[j][col]."""
    a, b = A[i][col], A[j][col]
    G = givens(len(A), i, j, math.atan2(-b, a))
    return G, matmul(G, A)

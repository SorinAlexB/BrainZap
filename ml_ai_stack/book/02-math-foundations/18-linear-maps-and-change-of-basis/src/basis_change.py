"""Linear maps, coordinates and change of basis from chapter 2.18.

Bases are stored as the columns of a square matrix. A linear map is either a matrix
(in standard coordinates) or a Python function from vectors to vectors.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def coordinates(B: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Coordinates of v in the basis whose vectors are the columns of B: solves B c = v."""
    return np.linalg.solve(B, v)


def transformation_matrix(phi: Callable[[np.ndarray], np.ndarray], B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Matrix of the linear map phi with respect to the basis B of the domain and C of the codomain.

    Column j holds the C-coordinates of phi(b_j), where b_j is column j of B.
    """
    cols = [coordinates(C, phi(B[:, j])) for j in range(B.shape[1])]
    return np.column_stack(cols)


def change_basis(A: np.ndarray, S: np.ndarray, T: np.ndarray) -> np.ndarray:
    """New matrix T^-1 A S, where S converts new domain coordinates to old and T new codomain to old."""
    return np.linalg.solve(T, A @ S)


def basis_change_matrix(B_old: np.ndarray, B_new: np.ndarray) -> np.ndarray:
    """Column j holds the B_old-coordinates of the j-th vector of B_new."""
    return np.linalg.solve(B_old, B_new)


def classify_map(A: np.ndarray, tol: float = 1e-10) -> dict[str, bool]:
    """Injective iff rank = number of columns; surjective iff rank = number of rows."""
    r = np.linalg.matrix_rank(A, tol=tol)
    m, n = A.shape
    inj, sur = bool(r == n), bool(r == m)
    return {"injective": inj, "surjective": sur, "bijective": inj and sur}


def char_poly_coefficients(A: np.ndarray) -> np.ndarray:
    """Coefficients of det(tI - A), highest power first."""
    return np.poly(A)


class AffineMap:
    """x -> A x + b."""

    def __init__(self, A: np.ndarray, b: np.ndarray):
        self.A, self.b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.A @ x + self.b

    def then(self, other: "AffineMap") -> "AffineMap":
        """Apply self first, then other: other(self(x)) = (A2 A1) x + (A2 b1 + b2)."""
        return AffineMap(other.A @ self.A, other.A @ self.b + other.b)

    def inverse(self) -> "AffineMap":
        """x -> A^-1 (x - b); needs A invertible."""
        Ai = np.linalg.inv(self.A)
        return AffineMap(Ai, -Ai @ self.b)

"""The SVD built from an eigendecomposition, plus low-rank tools, from chapter 2.8."""
from __future__ import annotations

import numpy as np


def svd_via_eig(A: np.ndarray, rel_tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compact SVD A = U diag(s) Vt from the eigendecomposition of A^T A.

    Eigenvectors of A^T A are the right singular vectors v_i, eigenvalues are
    sigma_i^2, and u_i = A v_i / sigma_i. Only singular values above
    rel_tol * sigma_1 are kept (u_i is undefined for sigma_i = 0). The default
    1e-7 sits just above the rounding noise of this route: an exactly zero
    singular value comes out as sqrt(about n * eps) * sigma_1, a few times 1e-8,
    and a smaller threshold would keep that noise as a fake singular value.

    This is the textbook construction, NOT a good algorithm: forming A^T A squares
    the condition number, so singular values below about sqrt(machine eps) * sigma_1
    are lost. Use np.linalg.svd in practice.
    """
    A = np.asarray(A, dtype=float)
    evals, V = np.linalg.eigh(A.T @ A)            # ascending, orthonormal columns
    order = np.argsort(evals)[::-1]
    evals, V = evals[order], V[:, order]
    s = np.sqrt(np.clip(evals, 0.0, None))        # rounding can make tiny eigenvalues negative
    if s.size == 0 or s[0] == 0:
        return np.zeros((A.shape[0], 0)), np.zeros(0), np.zeros((0, A.shape[1]))
    keep = s > rel_tol * s[0]
    s, V = s[keep], V[:, keep]
    U = (A @ V) / s
    return U, s, V.T


def low_rank_approx(A: np.ndarray, k: int) -> np.ndarray:
    """Best rank-k approximation (Eckart-Young): keep the k largest singular triples."""
    U, s, Vt = np.linalg.svd(np.asarray(A, dtype=float), full_matrices=False)
    k = max(0, min(k, s.size))
    return (U[:, :k] * s[:k]) @ Vt[:k]


def pinv_via_svd(A: np.ndarray, rel_tol: float = 1e-12) -> np.ndarray:
    """Moore-Penrose pseudo-inverse V diag(1/s) U^T, dropping singular values below rel_tol * s_max."""
    U, s, Vt = np.linalg.svd(np.asarray(A, dtype=float), full_matrices=False)
    if s.size == 0:
        return np.zeros(np.asarray(A).shape[::-1])
    inv = np.where(s > rel_tol * s[0], 1.0 / np.where(s == 0, 1.0, s), 0.0)
    return (Vt.T * inv) @ U.T


def condition_number(A: np.ndarray) -> float:
    """sigma_max / sigma_min (inf for a singular matrix)."""
    s = np.linalg.svd(np.asarray(A, dtype=float), compute_uv=False)
    return float(np.inf) if s[-1] == 0 else float(s[0] / s[-1])


def is_normal(A: np.ndarray, tol: float = 1e-10) -> bool:
    """A^T A = A A^T: the matrix commutes with its transpose (real case)."""
    return bool(np.allclose(A.T @ A, A @ A.T, atol=tol))


def evd_svd_relations(A: np.ndarray) -> dict[str, bool]:
    """For a symmetric A: singular values equal |eigenvalues|; for SPD A also U = V (up to column signs)."""
    U, s, Vt = np.linalg.svd(A)
    w = np.linalg.eigvalsh(A)
    out = {"sigma == |lambda|": bool(np.allclose(np.sort(s), np.sort(np.abs(w))))}
    if w.min() > 0:
        out["U == V up to signs"] = bool(np.allclose(np.abs(U.T @ Vt.T), np.eye(len(s)), atol=1e-8))
    return out

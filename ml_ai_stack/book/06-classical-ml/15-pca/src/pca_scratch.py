"""Principal component analysis from scratch, via the SVD of the centered data
and, for comparison, via the eigendecomposition of the covariance matrix."""
from __future__ import annotations

import numpy as np


def flip_signs(components: np.ndarray) -> np.ndarray:
    """Make the largest-magnitude entry of each component (row) positive.

    An eigenvector or singular vector is only defined up to sign; this is one
    deterministic convention (the one scikit-learn's PCA uses).
    """
    comps = np.array(components, dtype=float)
    idx = np.argmax(np.abs(comps), axis=1)
    signs = np.sign(comps[np.arange(len(comps)), idx])
    signs[signs == 0] = 1.0
    return comps * signs[:, None]


def align_signs(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Flip rows of A so that each has a non-negative dot product with the
    matching row of B. Use it before comparing components from two sources."""
    A = np.array(A, dtype=float)
    s = np.sign(np.sum(A * B, axis=1))
    s[s == 0] = 1.0
    return A * s[:, None]


class PCAScratch:
    """PCA by SVD. After fit:

    mean_                     column means of the training data
    components_               (k, d) orthonormal rows, the principal directions
    explained_variance_       (k,) variance of the data along each direction
    explained_variance_ratio_ (k,) that variance divided by the total variance
    singular_values_          (k,) singular values of the centered data
    """

    def __init__(self, n_components: int | float | None = None):
        self.n_components = n_components

    def fit(self, X: np.ndarray) -> "PCAScratch":
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        if n < 2:
            raise ValueError("need at least 2 rows")
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        var = S ** 2 / (n - 1)
        total = var.sum()
        ratio = var / total
        k = self._choose_k(ratio, min(n, d))
        self.n_components_ = k
        self.components_ = flip_signs(Vt[:k])
        self.singular_values_ = S[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.total_variance_ = float(total)
        return self

    def _choose_k(self, ratio: np.ndarray, max_k: int) -> int:
        nc = self.n_components
        if nc is None:
            return max_k
        if isinstance(nc, float) and 0 < nc < 1:
            # smallest k whose cumulative explained variance exceeds the fraction
            return int(np.searchsorted(np.cumsum(ratio), nc, side="right") + 1)
        if not 1 <= int(nc) <= max_k:
            raise ValueError(f"n_components must be in [1, {max_k}]")
        return int(nc)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Coordinates (scores) of X along the components."""
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Map scores back to the original space (the best rank-k reconstruction)."""
        return np.asarray(Z, dtype=float) @ self.components_ + self.mean_


def pca_by_eigh(X: np.ndarray, k: int):
    """Top-k eigenvalues and eigenvectors (as rows) of the sample covariance."""
    X = np.asarray(X, dtype=float)
    C = np.cov(X, rowvar=False)                  # divides by n - 1
    vals, vecs = np.linalg.eigh(C)               # ascending order
    order = np.argsort(vals)[::-1][:k]
    return vals[order], flip_signs(vecs[:, order].T)


def reconstruction_mse(X: np.ndarray, pca: PCAScratch) -> float:
    """Mean over rows of the squared reconstruction error ||x - x_hat||^2."""
    X = np.asarray(X, dtype=float)
    Xhat = pca.inverse_transform(pca.transform(X))
    return float(np.mean(np.sum((X - Xhat) ** 2, axis=1)))


def reconstruction_loss(X: np.ndarray, B: np.ndarray, Z: np.ndarray | None = None) -> float:
    """J = (1 / (n - 1)) sum_i ||x_i - x_tilde_i||^2 with x_tilde_i = mean + B z_i.

    B is (d, k) with orthonormal columns. With Z = None the codes are the orthogonal projection
    z_i = B^T (x_i - mean), which is the best choice of codes for a given B.
    """
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    Xc = X - mu
    if Z is None:
        Z = Xc @ B
    return float(np.sum((Xc - Z @ B.T) ** 2) / (len(X) - 1))


def best_codes(X: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Codes minimizing the reconstruction error for a fixed basis, by least squares (no projection formula assumed)."""
    Xc = np.asarray(X, dtype=float) - np.asarray(X, dtype=float).mean(axis=0)
    return np.linalg.lstsq(B, Xc.T, rcond=None)[0].T


def random_orthonormal_basis(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """A random (d, k) matrix with orthonormal columns (QR of a Gaussian matrix)."""
    return np.linalg.qr(rng.normal(size=(d, k)))[0]


def pca_gram(X: np.ndarray, k: int):
    """Top-k PCA for N << D through the N x N Gram matrix.

    If (Xc Xc^T) c = lam c then Xc^T c is an eigenvector of Xc^T Xc with the same eigenvalue lam; its norm is
    sqrt(lam), so dividing by it gives a unit vector. Returns (eigenvalues of the covariance with the n - 1
    divisor, components as rows with the same sign convention as PCAScratch).
    """
    X = np.asarray(X, dtype=float)
    n = len(X)
    Xc = X - X.mean(axis=0)
    G = Xc @ Xc.T                                 # n x n
    vals, C = np.linalg.eigh(G)
    order = np.argsort(vals)[::-1][:k]
    vals, C = vals[order], C[:, order]
    V = Xc.T @ C                                  # d x k, columns are unnormalized directions
    V /= np.linalg.norm(V, axis=0)
    return vals / (n - 1), flip_signs(V.T)

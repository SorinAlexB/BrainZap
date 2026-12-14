"""Reference solutions for the chapter 6.15 exercises.

Exercise 1 (by hand). Sigma = [[3, 1], [1, 3]] has trace 6 and determinant 8,
so lambda^2 - 6 lambda + 8 = 0 and lambda = 4, 2. For lambda = 4,
(Sigma - 4I)v = 0 gives -v1 + v2 = 0, so v1 = (1, 1)/sqrt(2); for lambda = 2,
v2 = (1, -1)/sqrt(2) (or its negative). PC1 explains 4/6 = 2/3 of the variance.
The sign convention (largest |entry| positive) has a tie for v2; any
deterministic rule, such as "first such entry", resolves it.

Exercise 2 (proof). With Xc = U S V^T, the scores are Z = Xc V_k = U_k S_k, so
Z^T Z / (n - 1) = S_k U_k^T U_k S_k / (n - 1) = S_k^2 / (n - 1), a diagonal
matrix whose entries are the explained variances.

Exercise 3 (convergence). Each step multiplies the error along component j
by lambda_j / lambda_1, so the gap between the first two eigenvalues decides
the speed: the error shrinks like (lambda_2 / lambda_1)^t.

Exercise 4 (whitening). After whitening every retained direction has variance
1, so distance-based methods stop being dominated by the first component.
But a low-variance direction, often mostly noise, is blown up to the same
importance as the main signal, which can hurt; keep k small or skip whitening.

Exercise 5 (best k). Too small a k throws away real signal (bias); too large
a k keeps noise directions (variance). For noise of std 4 on digits (seed 0),
the mean squared error to the clean images is 16.0 before denoising and
9.9, 7.6, 7.1, 7.5, 9.1, 11.1, 16.0 for k = 5, 10, 15, 20, 30, 40, 64: best
near k = 15, and back to the raw noise level at k = 64 (no projection).
"""
from __future__ import annotations

import numpy as np

from pca_scratch import PCAScratch, flip_signs


def score_covariance(X: np.ndarray, k: int) -> np.ndarray:
    """Sample covariance matrix of the first k PCA scores. It is diagonal,
    with the explained variances on the diagonal: the scores are uncorrelated."""
    Z = PCAScratch(k).fit_transform(X)
    return np.cov(Z, rowvar=False)


def power_iteration_top_component(X: np.ndarray, n_iter: int = 500, seed: int = 0):
    """First principal direction and its variance by power iteration on the
    covariance, never forming it: v <- Xc^T (Xc v), then normalize."""
    X = np.asarray(X, float)
    Xc = X - X.mean(0)
    v = np.random.default_rng(seed).normal(size=X.shape[1])
    v /= np.linalg.norm(v)
    for _ in range(n_iter):
        w = Xc.T @ (Xc @ v)
        v = w / np.linalg.norm(w)
    lam = float(v @ (Xc.T @ (Xc @ v)) / (len(X) - 1))
    return flip_signs(v[None])[0], lam


def whiten(X: np.ndarray, k: int) -> np.ndarray:
    """PCA scores divided by the square root of their variances, so the result
    has identity covariance (the same as PCA(whiten=True) in scikit-learn)."""
    p = PCAScratch(k).fit(X)
    return p.transform(X) / np.sqrt(p.explained_variance_)


def denoise(X_noisy: np.ndarray, k: int) -> np.ndarray:
    """Project onto the top-k components of the noisy data and reconstruct.
    Isotropic noise spreads over all d directions while the signal sits mostly
    in a few, so dropping the rest removes more noise than signal."""
    p = PCAScratch(k).fit(X_noisy)
    return p.inverse_transform(p.transform(X_noisy))

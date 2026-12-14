"""Exact t-SNE from scratch (van der Maaten and Hinton 2008), plus a simple
neighbourhood-preservation score for comparing embeddings."""
from __future__ import annotations

import numpy as np


def sq_dists(X: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance matrix with an exact zero diagonal."""
    X = np.asarray(X, float)
    s = (X ** 2).sum(1)
    D = np.maximum(s[:, None] + s[None, :] - 2 * X @ X.T, 0.0)
    np.fill_diagonal(D, 0.0)
    return D


def conditional_probabilities(D: np.ndarray, perplexity: float, tol: float = 1e-5,
                              max_iter: int = 100, return_sigma: bool = False):
    """Row-stochastic matrix P[i, j] = p_{j|i} from squared distances D.

    p_{j|i} is proportional to exp(-beta_i * D[i, j]), with p_{i|i} = 0, and
    beta_i = 1 / (2 sigma_i^2) is found by bisection so that the entropy of row
    i equals log(perplexity) (natural log, so perplexity = exp(entropy)).
    With return_sigma=True, returns (P, sigma) where sigma[i] = sqrt(1 / (2 beta_i)).
    """
    D = np.asarray(D, float)
    n = len(D)
    target = np.log(perplexity)
    P = np.zeros((n, n))
    betas = np.ones(n)
    for i in range(n):
        d = np.delete(D[i], i)
        lo, hi, beta = 0.0, np.inf, 1.0
        for _ in range(max_iter):
            w = np.exp(-(d - d.min()) * beta)        # shift by min for stability
            p = w / w.sum()
            H = -np.sum(p[p > 0] * np.log(p[p > 0]))
            if abs(H - target) < tol:
                break
            if H > target:                           # too flat: increase beta (narrower)
                lo = beta
                beta = beta * 2 if hi == np.inf else (beta + hi) / 2
            else:
                hi = beta
                beta = (beta + lo) / 2
        P[i, np.arange(n) != i] = p
        betas[i] = beta
    if return_sigma:
        return P, np.sqrt(1.0 / (2.0 * betas))
    return P


def joint_probabilities(X: np.ndarray, perplexity: float = 30.0) -> np.ndarray:
    """Symmetric P with p_ij = (p_{j|i} + p_{i|j}) / (2n); sums to 1."""
    Pc = conditional_probabilities(sq_dists(X), perplexity)
    P = (Pc + Pc.T) / (2 * len(Pc))
    return np.maximum(P, 1e-12)


def q_matrix(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Student-t similarities in the embedding: q_ij proportional to
    (1 + ||y_i - y_j||^2)^-1. Returns (Q, the unnormalized kernel W)."""
    W = 1.0 / (1.0 + sq_dists(Y))
    np.fill_diagonal(W, 0.0)
    Q = np.maximum(W / W.sum(), 1e-12)
    return Q, W


def kl_divergence(P: np.ndarray, Y: np.ndarray) -> float:
    """KL(P || Q) = sum p_ij log(p_ij / q_ij) over i != j."""
    Q, _ = q_matrix(Y)
    mask = ~np.eye(len(P), dtype=bool)
    return float(np.sum(P[mask] * np.log(P[mask] / Q[mask])))


def kl_gradient(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """dKL/dy_i = 4 * sum_j (p_ij - q_ij) * (y_i - y_j) / (1 + ||y_i - y_j||^2)."""
    Q, W = q_matrix(Y)
    M = (P - Q) * W
    np.fill_diagonal(M, 0.0)
    return 4.0 * (M.sum(1)[:, None] * Y - M @ Y)


def tsne(X: np.ndarray, n_components: int = 2, perplexity: float = 30.0, n_iter: int = 1000,
         early_exaggeration: float = 12.0, exaggeration_iters: int = 250,
         learning_rate: float | None = None, seed: int = 0) -> tuple[np.ndarray, float]:
    """Exact t-SNE by gradient descent with momentum and adaptive gains.

    Schedule as in the original paper and scikit-learn: P is multiplied by
    early_exaggeration for the first exaggeration_iters steps with momentum 0.5,
    then momentum 0.8. Initial points ~ N(0, 1e-4 I). Returns (Y, final KL).
    """
    X = np.asarray(X, float)
    n = len(X)
    P = joint_probabilities(X, perplexity)
    if learning_rate is None:
        learning_rate = max(n / early_exaggeration / 4, 50.0)   # scikit-learn's "auto"
    rng = np.random.default_rng(seed)
    Y = 1e-2 * rng.standard_normal((n, n_components))
    update = np.zeros_like(Y)
    gains = np.ones_like(Y)
    for it in range(n_iter):
        exaggerate = it < exaggeration_iters
        momentum = 0.5 if exaggerate else 0.8
        grad = kl_gradient(P * early_exaggeration if exaggerate else P, Y)
        flipped = update * grad < 0          # gradient points against the last step
        gains = np.where(flipped, gains + 0.2, gains * 0.8)
        gains = np.maximum(gains, 0.01)
        update = momentum * update - learning_rate * gains * grad
        Y = Y + update
    return Y, kl_divergence(P, Y)


def knn_preservation(X: np.ndarray, Y: np.ndarray, k: int = 10) -> float:
    """Average fraction of each point's k nearest neighbours in X that are
    also among its k nearest neighbours in the embedding Y."""
    Dx, Dy = sq_dists(X), sq_dists(Y)
    np.fill_diagonal(Dx, np.inf)
    np.fill_diagonal(Dy, np.inf)
    nx = np.argsort(Dx, axis=1)[:, :k]
    ny = np.argsort(Dy, axis=1)[:, :k]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(nx, ny)]))


def pca_2d(X: np.ndarray) -> np.ndarray:
    """Project centered data onto its top two principal directions (via SVD).
    The sign of each axis is arbitrary, which does not affect distances."""
    Xc = np.asarray(X, float) - np.mean(X, axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T

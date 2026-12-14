"""Entropy, cross-entropy, KL divergence and mutual information (chapter 3.14).

Every function takes a `base`: 2 for bits, e (the default) for nats.
Terms with p = 0 contribute 0, by the convention 0 * log 0 = 0.
"""
from __future__ import annotations

import numpy as np


def _check_dist(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if np.any(p < 0) or not np.isclose(p.sum(), 1.0):
        raise ValueError("probabilities must be non-negative and sum to 1")
    return p


def entropy(p, base: float = np.e) -> float:
    """H(p) = -sum p log p."""
    p = _check_dist(p)
    nz = p > 0
    return float(-(p[nz] * np.log(p[nz])).sum() / np.log(base)) + 0.0   # + 0.0 turns -0.0 into 0.0


def cross_entropy(p, q, base: float = np.e) -> float:
    """H(p, q) = -sum p log q: average code length using a code built for q on data from p."""
    p, q = _check_dist(p), _check_dist(q)
    nz = p > 0
    if np.any(q[nz] == 0):
        return float("inf")
    return float(-(p[nz] * np.log(q[nz])).sum() / np.log(base))


def kl_divergence(p, q, base: float = np.e) -> float:
    """KL(p || q) = sum p log(p / q) = H(p, q) - H(p). Not symmetric."""
    p, q = _check_dist(p), _check_dist(q)
    nz = p > 0
    if np.any(q[nz] == 0):
        return float("inf")
    return float((p[nz] * np.log(p[nz] / q[nz])).sum() / np.log(base))


def binary_log_loss(y, q, eps: float = 1e-15) -> float:
    """Mean of -[y log q + (1 - y) log(1 - q)] in nats; q is P(y = 1), clipped to [eps, 1 - eps]."""
    y = np.asarray(y, dtype=float)
    q = np.clip(np.asarray(q, dtype=float), eps, 1 - eps)
    return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())


def categorical_cross_entropy_from_logits(logits, labels) -> float:
    """Mean of -log softmax(logits)[label], computed stably with log-sum-exp."""
    z = np.asarray(logits, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(z)), np.asarray(labels)].mean())


def mutual_information(joint, base: float = np.e) -> float:
    """I(X; Y) = KL(p(x, y) || p(x) p(y)) for a joint probability table."""
    pxy = np.asarray(joint, dtype=float)
    pxy = pxy / pxy.sum()
    px, py = pxy.sum(axis=1, keepdims=True), pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    return float((pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])).sum() / np.log(base))


def joint_table(x, y) -> np.ndarray:
    """Empirical joint distribution of two discrete label arrays."""
    xs, xi = np.unique(x, return_inverse=True)
    ys, yi = np.unique(y, return_inverse=True)
    t = np.zeros((xs.size, ys.size))
    np.add.at(t, (xi, yi), 1)
    return t / t.sum()

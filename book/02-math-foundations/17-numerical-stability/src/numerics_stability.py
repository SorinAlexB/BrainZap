"""Numerically stable versions of the functions ML code computes most often
(chapter 2.17), next to the naive versions that fail."""
from __future__ import annotations

import numpy as np


def logsumexp_naive(z) -> float:
    return float(np.log(np.sum(np.exp(np.asarray(z, dtype=float)))))


def logsumexp(z) -> float:
    """log(sum(exp(z))) computed as m + log(sum(exp(z - m))) with m = max(z)."""
    z = np.asarray(z, dtype=float)
    m = z.max()
    if not np.isfinite(m):
        return float(m)          # all -inf gives -inf; any +inf gives +inf
    return float(m + np.log(np.sum(np.exp(z - m))))


def softmax_naive(z) -> np.ndarray:
    e = np.exp(np.asarray(z, dtype=float))
    return e / e.sum()


def softmax(z) -> np.ndarray:
    """exp(z - max z) / sum(exp(z - max z)): same values, no overflow."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def log_softmax(z) -> np.ndarray:
    """z - logsumexp(z), accurate even where softmax(z) underflows to 0."""
    z = np.asarray(z, dtype=float)
    return z - logsumexp(z)


def sigmoid_naive(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def sigmoid(z):
    """1/(1 + e^-z) for z >= 0 and e^z/(1 + e^z) for z < 0, so exp never overflows."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def softplus(z):
    """log(1 + e^z) computed as max(z, 0) + log1p(e^-|z|)."""
    z = np.asarray(z, dtype=float)
    return np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))


def log_sigmoid(z):
    """log(sigmoid(z)) = -softplus(-z)."""
    return -softplus(-np.asarray(z, dtype=float))


def bce_naive(z, y):
    """Binary cross-entropy computed from probabilities p = sigmoid(z): fails for large |z|."""
    p = sigmoid_naive(z)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def bce_with_logits(z, y):
    """Binary cross-entropy from logits: softplus(z) - y z, stable for every z."""
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    return softplus(z) - y * z


def variance_naive(x) -> float:
    """E[x^2] - E[x]^2: suffers catastrophic cancellation when |mean| >> std."""
    x = np.asarray(x, dtype=float)
    return float(np.mean(x * x) - np.mean(x) ** 2)


def variance_two_pass(x) -> float:
    """Mean of squared deviations from the mean (population variance)."""
    x = np.asarray(x, dtype=float)
    return float(np.mean((x - x.mean()) ** 2))


def digits_lost(A) -> float:
    """log10 of the 2-norm condition number: roughly how many significant digits
    a linear solve with A can lose."""
    return float(np.log10(np.linalg.cond(np.asarray(A, dtype=float))))

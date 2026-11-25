"""Loss functions from chapter 8.6, written with NumPy, plus their gradients.

Every loss returns the mean over examples (the "mean" reduction), matching
the PyTorch default.
"""
from __future__ import annotations

import numpy as np

Array = np.ndarray


def mse(pred: Array, target: Array) -> float:
    """Mean squared error: mean((pred - target)^2)."""
    return float(np.mean((np.asarray(pred) - np.asarray(target)) ** 2))


def mae(pred: Array, target: Array) -> float:
    """Mean absolute error: mean(|pred - target|)."""
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(target))))


def huber(pred: Array, target: Array, delta: float = 1.0) -> float:
    """Quadratic for |r| <= delta, linear beyond: 0.5 r^2 or delta (|r| - delta/2)."""
    r = np.abs(np.asarray(pred, dtype=float) - np.asarray(target, dtype=float))
    return float(np.mean(np.where(r <= delta, 0.5 * r ** 2, delta * (r - 0.5 * delta))))


def log_sigmoid(z: Array) -> Array:
    """log(sigmoid(z)) = -log(1 + exp(-z)), without overflow or log(0)."""
    z = np.asarray(z, dtype=float)
    return np.minimum(z, 0.0) - np.log1p(np.exp(-np.abs(z)))


def bce_naive(z: Array, y: Array) -> float:
    """Binary cross-entropy through an explicit sigmoid. Fails for large |z|."""
    p = 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))
    y = np.asarray(y, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def bce_from_probs(p: Array, y: Array, eps: float = 0.0) -> float:
    """BCE given probabilities; optionally clipped to [eps, 1 - eps]."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps) if eps else np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def bce_with_logits(z: Array, y: Array) -> float:
    """BCE from logits, stable: max(z, 0) - z*y + log(1 + exp(-|z|))."""
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def bce_with_logits_grad(z: Array, y: Array) -> Array:
    """d(mean BCE)/dz = (sigmoid(z) - y) / N."""
    z = np.asarray(z, dtype=float)
    return (np.exp(log_sigmoid(z)) - np.asarray(y, dtype=float)) / z.size


def log_softmax(z: Array) -> Array:
    """Row-wise log-softmax: z - logsumexp(z)."""
    z = np.asarray(z, dtype=float)
    m = z.max(axis=-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=-1, keepdims=True))


def cross_entropy(logits: Array, y: Array, label_smoothing: float = 0.0) -> float:
    """Mean softmax cross-entropy of integer labels y.

    With label smoothing eps the target distribution is (1 - eps) * onehot + eps / K.
    """
    logp = log_softmax(logits)
    N, K = logp.shape
    q = np.full((N, K), label_smoothing / K)
    q[np.arange(N), y] += 1.0 - label_smoothing
    return float(-(q * logp).sum(axis=1).mean())


def cross_entropy_grad(logits: Array, y: Array, label_smoothing: float = 0.0) -> Array:
    """d(mean CE)/d logits = (softmax - q) / N."""
    logp = log_softmax(logits)
    N, K = logp.shape
    q = np.full((N, K), label_smoothing / K)
    q[np.arange(N), y] += 1.0 - label_smoothing
    return (np.exp(logp) - q) / N


def nll(log_probs: Array, y: Array) -> float:
    """Negative log-likelihood of integer labels, given log-probabilities."""
    log_probs = np.asarray(log_probs, dtype=float)
    return float(-log_probs[np.arange(len(y)), y].mean())


def entropy(p: Array) -> Array:
    """Row-wise Shannon entropy in nats, with 0 log 0 = 0."""
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(axis=-1)


def kl_divergence(p: Array, q: Array) -> Array:
    """Row-wise KL(p || q) in nats. Infinite if q = 0 where p > 0."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 0, p * (np.log(p) - np.log(q)), 0.0).sum(axis=-1)


def gaussian_nll(mu: Array, var: Array, target: Array) -> float:
    """Mean negative log-likelihood of target under N(mu, var), including the constant."""
    mu, var, t = (np.asarray(a, dtype=float) for a in (mu, var, target))
    return float(np.mean(0.5 * (np.log(2 * np.pi * var) + (t - mu) ** 2 / var)))


def best_constant(y: Array, loss: str, delta: float = 1.0, iters: int = 200) -> float:
    """The constant c minimising mean loss(c, y): mean for MSE, median for MAE,
    and for Huber the solution found by bisection on its monotone derivative."""
    y = np.asarray(y, dtype=float)
    if loss == "mse":
        return float(y.mean())
    if loss == "mae":
        return float(np.median(y))
    if loss == "huber":
        lo, hi = y.min(), y.max()
        for _ in range(iters):
            c = 0.5 * (lo + hi)
            g = np.clip(c - y, -delta, delta).mean()     # derivative of mean Huber at c
            lo, hi = (c, hi) if g < 0 else (lo, c)
        return float(0.5 * (lo + hi))
    raise ValueError(f"unknown loss {loss!r}")

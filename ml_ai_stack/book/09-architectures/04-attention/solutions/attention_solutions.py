"""Reference solutions for the chapter 9.4 exercises.

Exercise 2 (numbers). One float16 attention matrix for batch 1, 32 heads and T = 8,192 is
32 * 8192^2 * 2 bytes = 4,294,967,296 bytes = 4 GiB, per layer. At T = 131,072 it is 256 times
more (1 TiB). This is why long-context kernels never store the full matrix.

Exercise 1 (written part). The temperature plays the role of sqrt(d_k): dividing the scores
by a larger number softens the weights, a smaller one sharpens them towards a hard lookup.

Exercise 3 (written part). Large scores make p nearly one-hot, and then diag(p) - p p^T is
nearly zero: almost no gradient passes through the softmax. Scaling by 1/sqrt(d_k) keeps the
scores at unit variance, away from that regime.

Exercise 4 (written part). Only H_kv key/value heads are stored instead of H_q, so the cache
shrinks by H_q / H_kv = 32 / 8 = 4.
"""
from __future__ import annotations

import numpy as np

from attention_core import softmax


def soft_lookup(query: np.ndarray, keys: np.ndarray, values: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Attention for one query: values weighted by softmax(keys @ query / temperature).

    As temperature -> 0 the weights become one-hot on the best-matching key: a hard lookup.
    """
    return softmax(keys @ query / temperature) @ values


def attention_matrix_bytes(seq_len: int, heads: int = 1, batch: int = 1, bytes_per_value: int = 2) -> int:
    """Memory to store all attention weights of one layer explicitly."""
    return batch * heads * seq_len * seq_len * bytes_per_value


def softmax_jacobian(scores: np.ndarray) -> np.ndarray:
    """d softmax(s) / d s = diag(p) - p p^T for a 1-D score vector s."""
    p = softmax(scores)
    return np.diag(p) - np.outer(p, p)


def grouped_query_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = False) -> np.ndarray:
    """Attention where groups of query heads share one key/value head.

    q: (batch, H_q, T, d); k, v: (batch, H_kv, T, d) with H_q a multiple of H_kv.
    Query head j uses key/value head j // (H_q // H_kv). H_kv = 1 is multi-query attention.
    """
    group = q.shape[1] // k.shape[1]
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    if causal:
        t = q.shape[2]
        scores = np.where(np.tril(np.ones((t, t), dtype=bool)), scores, -np.inf)
    return softmax(scores) @ v


def attention_backward(q: np.ndarray, k: np.ndarray, v: np.ndarray, grad_out: np.ndarray):
    """Gradients of L with respect to q, k, v for out = softmax(q k^T / sqrt(d)) v, given dL/dout.

    With S = q k^T / sqrt(d), P = softmax(S) row-wise, O = P V:
      dV = P^T dO
      dP = dO V^T
      dS = P * (dP - rowsum(dP * P))      (softmax backward, row by row)
      dQ = dS K / sqrt(d),  dK = dS^T Q / sqrt(d)
    """
    d = q.shape[-1]
    swap = lambda a: np.swapaxes(a, -1, -2)  # noqa: E731
    P = softmax(q @ swap(k) / np.sqrt(d))
    dV = swap(P) @ grad_out
    dP = grad_out @ swap(v)
    dS = P * (dP - np.sum(dP * P, axis=-1, keepdims=True))
    dQ = dS @ k / np.sqrt(d)
    dK = swap(dS) @ q / np.sqrt(d)
    return dQ, dK, dV

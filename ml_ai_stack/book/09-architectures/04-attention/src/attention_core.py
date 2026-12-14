"""Attention from scratch in NumPy: scaled dot-product, masks, additive attention, multi-head.

Shapes: queries (..., T_q, d_k), keys (..., T_k, d_k), values (..., T_k, d_v).
Boolean masks follow torch.nn.functional.scaled_dot_product_attention: True means
"this query may attend to this key", False means blocked.
"""
from __future__ import annotations

import numpy as np


def softmax(a: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax: subtract the max before exponentiating."""
    a = a - np.max(a, axis=axis, keepdims=True)
    e = np.exp(a)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(t_q: int, t_k: int | None = None) -> np.ndarray:
    """Boolean (t_q, t_k) mask, True on and below the diagonal: query i sees keys 0..i."""
    t_k = t_q if t_k is None else t_k
    return np.tril(np.ones((t_q, t_k), dtype=bool))


def scaled_dot_product_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray,
                                 mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """softmax(q k^T / sqrt(d_k) + mask) v. Returns (output, attention weights)."""
    d_k = q.shape[-1]
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores, axis=-1)
    return weights @ v, weights


def additive_scores(q: np.ndarray, k: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, w_v: np.ndarray) -> np.ndarray:
    """Bahdanau-style scores: score[i, j] = w_v . tanh(W_q q_i + W_k k_j). Shapes (T_q, T_k)."""
    hidden = np.tanh((q @ W_q.T)[:, None, :] + (k @ W_k.T)[None, :, :])   # (T_q, T_k, d_att)
    return hidden @ w_v


class MultiHeadAttention:
    """Multi-head attention with the same parameters as torch.nn.MultiheadAttention.

    in_proj_weight (3E, E) stacks W_q, W_k, W_v; in_proj_bias (3E,); out_proj_weight (E, E);
    out_proj_bias (E,). Inputs are batch-first: (batch, T, E).
    """

    def __init__(self, embed_dim: int, num_heads: int, rng: np.random.Generator | None = None) -> None:
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        rng = np.random.default_rng(0) if rng is None else rng
        self.E, self.h, self.d = embed_dim, num_heads, embed_dim // num_heads
        s = 1.0 / np.sqrt(embed_dim)
        self.in_proj_weight = rng.uniform(-s, s, size=(3 * embed_dim, embed_dim))
        self.in_proj_bias = np.zeros(3 * embed_dim)
        self.out_proj_weight = rng.uniform(-s, s, size=(embed_dim, embed_dim))
        self.out_proj_bias = np.zeros(embed_dim)

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        b, t, _ = x.shape
        return x.reshape(b, t, self.h, self.d).transpose(0, 2, 1, 3)        # (b, h, t, d)

    def __call__(self, query: np.ndarray, key: np.ndarray, value: np.ndarray,
                 attn_mask: np.ndarray | None = None,
                 key_padding_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Returns (output (b, T_q, E), weights averaged over heads (b, T_q, T_k)).

        attn_mask: bool (T_q, T_k), True = allowed. key_padding_mask: bool (b, T_k),
        True = this key is padding and must be ignored (PyTorch's convention for this argument).
        """
        W_q, W_k, W_v = np.split(self.in_proj_weight, 3)
        b_q, b_k, b_v = np.split(self.in_proj_bias, 3)
        q = self._split_heads(query @ W_q.T + b_q)
        k = self._split_heads(key @ W_k.T + b_k)
        v = self._split_heads(value @ W_v.T + b_v)
        mask = np.ones((query.shape[0], 1, query.shape[1], key.shape[1]), dtype=bool)
        if attn_mask is not None:
            mask = mask & attn_mask[None, None]
        if key_padding_mask is not None:
            mask = mask & ~key_padding_mask[:, None, None, :]
        out, weights = scaled_dot_product_attention(q, k, v, mask)           # (b, h, T_q, d)
        b, _, t_q, _ = out.shape
        out = out.transpose(0, 2, 1, 3).reshape(b, t_q, self.E)               # concatenate heads
        return out @ self.out_proj_weight.T + self.out_proj_bias, weights.mean(axis=1)


def attention_flops(t: int, d: int) -> int:
    """Multiply-adds of q k^T plus weights @ v for one head: 2 * t^2 * d."""
    return 2 * t * t * d

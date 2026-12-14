"""Back-of-the-envelope arithmetic for reading frontier claims.

These are approximations used in the scaling-law literature and in model
cards; each function says which approximation it uses.
"""
from __future__ import annotations

from math import comb, sqrt

import numpy as np
from scipy.stats import binom


def train_flops(n_params: float, n_tokens: float) -> float:
    """Approximate training compute C = 6 * N * D floating-point operations.

    The factor 6 counts about 2 operations per parameter per token for the
    forward pass and 4 for the backward pass in a dense transformer; it ignores
    attention over long contexts.
    """
    return 6.0 * n_params * n_tokens


def compute_optimal(flops: float, tokens_per_param: float = 20.0) -> tuple[float, float]:
    """Parameters N and tokens D that spend `flops` with D = tokens_per_param * N.

    The default of about 20 tokens per parameter is a rule of thumb read off
    Hoffmann et al. (2022), not an exact law. Solves 6 * N * (r * N) = C.
    """
    if flops <= 0 or tokens_per_param <= 0:
        raise ValueError("flops and tokens_per_param must be positive")
    n = sqrt(flops / (6.0 * tokens_per_param))
    return n, tokens_per_param * n


def weights_bytes(n_params: float, bytes_per_param: float = 2.0) -> float:
    """Memory for the weights alone (2 bytes per parameter for 16-bit floats)."""
    return n_params * bytes_per_param


def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, seq_len: int,
                   batch: int = 1, bytes_per_value: float = 2.0) -> float:
    """Memory for the key-value cache of a decoder-only transformer.

    Each layer stores one key and one value vector (size kv_heads * head_dim)
    per token per sequence.
    """
    return 2.0 * layers * kv_heads * head_dim * seq_len * batch * bytes_per_value


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimate (Chen et al., 2021).

    n samples were drawn for a problem, c of them were correct; the result is
    the probability that at least one of k samples drawn without replacement
    from those n is correct: 1 - C(n - c, k) / C(n, k).
    """
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("need 0 <= c <= n and 1 <= k <= n")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def majority_vote_accuracy(p: float, k: int) -> float:
    """Chance a majority of k independent samples is right, for a two-answer question.

    Each sample is right with probability p; k must be odd. Real model errors
    are correlated, so this is an illustration, not a prediction.
    """
    if k % 2 == 0 or k < 1 or not 0 <= p <= 1:
        raise ValueError("k must be a positive odd integer and p in [0, 1]")
    return float(binom.sf(k // 2, k, p))


def majority_vote_mixed(p_values: np.ndarray, k: int) -> float:
    """Average majority-vote accuracy over questions whose per-sample accuracy differs."""
    p = np.asarray(p_values, dtype=float)
    return float(np.mean(binom.sf(k // 2, k, p)))

"""Reference solutions for the chapter 12.18 exercises.

Exercise 1. (a) 2 * 40 layers * 8 KV heads * 128 * 2 bytes = 163,840 bytes = 160 KiB per token.
(b) 80 - 26 - 4 = 50 GB free; one 8,192-token sequence needs 163,840 * 8,192 = 1.342 GB,
    so 37 sequences fit (37.25, rounded down).
(c) Without GQA the cache is 5 times larger (40 KV heads instead of 8): 6.71 GB per sequence,
    so only 7 sequences fit.

Exercise 2. (a) alpha = min(.6,.3) + min(.3,.3) + min(.1,.4) = 0.3 + 0.3 + 0.1 = 0.7.
(b) max(0, p - q) = [0.3, 0, 0], normalised [1, 0, 0]: after a rejection the token is always 0,
    the only token the draft under-proposes.
(c) (1 - 0.7^3) / (1 - 0.7) = 0.657 / 0.3 = 2.19 tokens per target pass.

Exercise 4. alpha = 0.8, c = 0.05: best gamma = 8, speed-up about 3.09.
alpha = 0.6, c = 0.2: best gamma = 2, speed-up about 1.40. Each extra draft is accepted only if all
earlier ones were (probability alpha^i), so with a low alpha the later drafts are almost always
thrown away while their cost c is still paid.

Exercise 5. Under the shortcut, P(x) = min(p(x), q(x)) + (1 - alpha) p(x), where
alpha = sum min(p, q). It equals p only if alpha = 1 (p = q). Every token with q(x) >= p(x) is already emitted with
probability p(x) by acceptance alone, so the extra (1 - alpha) p(x) over-weights it; the tokens the
draft under-proposes get too little. For p = [.6, .3, .1], q = [.3, .3, .4] the shortcut gives
[.48, .39, .13] instead of p.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from infer_opt import kv_cache_bytes


def max_batch(free_bytes: float, n_layers: int, n_kv_heads: int, d_head: int, seq_len: int,
              bytes_per_value: int = 2) -> int:
    """Exercise 1. Largest number of full-length sequences whose KV cache fits in free_bytes."""
    per_seq = kv_cache_bytes(n_layers, n_kv_heads, d_head, seq_len, 1, bytes_per_value)
    return int(free_bytes // per_seq)


def quantize_asymmetric(x: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, float, int]:
    """Exercise 3. Map [min(x), max(x)] onto unsigned codes 0 .. 2^bits - 1.

    Returns (codes, scale, zero_point) with x ≈ (codes - zero_point) * scale.
    """
    qmax = 2 ** bits - 1
    lo, hi = min(float(x.min()), 0.0), max(float(x.max()), 0.0)   # keep 0 exactly representable
    scale = max(hi - lo, 1e-12) / qmax
    zero_point = int(round(-lo / scale))
    codes = torch.clamp(torch.round(x / scale) + zero_point, 0, qmax).to(torch.int32)
    return codes, scale, zero_point


def dequantize_asymmetric(codes: torch.Tensor, scale: float, zero_point: int) -> torch.Tensor:
    """Exercise 3. Back to floats."""
    return (codes - zero_point).float() * scale


def speedup(alpha: float, gamma: int, c: float) -> float:
    """Exercise 4. Expected wall-time improvement factor (Leviathan et al. 2023)."""
    tokens = gamma + 1.0 if alpha == 1.0 else (1 - alpha ** (gamma + 1)) / (1 - alpha)
    return tokens / (gamma * c + 1)


def best_gamma(alpha: float, c: float, max_gamma: int = 20) -> tuple[int, float]:
    """Exercise 4. The gamma in 1..max_gamma with the largest speed-up, and that speed-up."""
    g = max(range(1, max_gamma + 1), key=lambda k: speedup(alpha, k, c))
    return g, speedup(alpha, g, c)


def emitted_distribution(p: np.ndarray, q: np.ndarray, residual: str = "correct") -> np.ndarray:
    """Exercise 5. Exact distribution of the first emitted token for one draft x ~ q."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if residual == "correct":
        r = np.maximum(p - q, 0.0)
        r = r / r.sum() if r.sum() > 0 else p
    elif residual == "target":
        r = p
    else:
        raise ValueError(residual)
    out = np.zeros_like(p)
    for x in range(len(p)):
        if q[x] == 0:
            continue
        accept = min(1.0, p[x] / q[x])
        out[x] += q[x] * accept
        out += q[x] * (1 - accept) * r
    return out


def nf4_block_sweep(w, blocks):
    """Exercise 6. Smaller blocks isolate outliers, so the error falls, while the scales cost 32 / block bits per weight:
    block 256 gives about 4.125 bits, block 16 gives 6 bits. Error falls monotonically for heavy-tailed weights."""
    from nf4_quant import bits_per_weight, mse, nf4_levels, quantize_dequantize
    return [(mse(quantize_dequantize(w, nf4_levels(), block=b), w), bits_per_weight(block=b)) for b in blocks]


def exercise4b() -> dict[str, tuple[int, float]]:
    """Exercise 4 (b). With Step 13's greedy acceptance rates, the 1-layer draft (c = 0.15) peaks at
    gamma = 3 with about 1.59x, while the free bigram draft (c = 0) keeps improving with gamma towards
    1 / (1 - alpha) = 2.17x. A weaker draft can win when it costs nothing: what matters is accepted
    tokens per unit of time, not the acceptance rate alone."""
    return {"1-layer GPT": best_gamma(0.64, 0.15), "bigram table": best_gamma(0.54, 0.0)}

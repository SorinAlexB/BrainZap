"""Solutions to the exercises of chapter 12.10."""
from __future__ import annotations

import math

import torch

from long_context import apply_rope, causal_mask, kv_cache_bytes, rope_frequencies


def cache_gib(layers: int, kv_heads: int, head_dim: int, tokens: int, batch: int, bytes_per_value: int) -> float:
    """Exercise 1. KV cache size in GiB.

    24 layers, 4 KV heads, head dim 64, 100,000 tokens, batch 4, 1 byte: 2*24*4*64*100000*4 bytes
    = 4.9152e9 bytes = 4.58 GiB. With 16 key-value heads the cache is 16/4 = 4 times larger.
    """
    return kv_cache_bytes(layers, kv_heads, head_dim, tokens, batch, bytes_per_value) / 2 ** 30


def max_window(d_model: int, ratio: float) -> float:
    """Exercise 2. Largest W with 4 n W d <= ratio * 24 n d^2, i.e. W <= 6 d ratio.

    n cancels, because both costs are linear in n once the window is fixed. For d = 4096 and
    ratio 0.25 the answer is 6144.
    """
    return 6.0 * d_model * ratio


def incomplete_pairs(d_head: int, train_len: int, base: float = 10000.0) -> int:
    """Exercise 3. Number of pairs with theta_i * (train_len - 1) < 2 pi.

    For d_head = 64 this gives 11 pairs at 2,048 and 9 at 4,096 (see the tests). Position
    interpolation to 16,384 uses scale train_len / 16384 (0.125 from 2,048 and 0.25 from 4,096);
    the pair count is a property of the training length and does not change: interpolation
    makes the angles stay inside the trained range instead of changing which pairs are slow.
    """
    theta = rope_frequencies(d_head, base)
    return int((theta * (train_len - 1) < 2 * math.pi).sum())


def alibi_weights(T: int, slope: float) -> torch.Tensor:
    """Exercise 4. Softmax of -slope * distance over the T keys of the last query (equal raw scores).

    Neighbouring keys differ in distance by 1, so their weights differ by the factor exp(-slope).
    Slope 1/2 concentrates on the last few keys; slope 1/256 is almost uniform over 64 keys.
    """
    dist = torch.arange(T - 1, -1, -1, dtype=torch.float64)       # key j is T-1-j steps back
    return torch.softmax(-slope * dist, dim=0)


class RollingCache:
    """Exercise 5. Fixed-size ring buffer of keys and values."""

    def __init__(self, window: int, d: int):
        self.window = window
        self.k = torch.zeros(window, d)
        self.v = torch.zeros(window, d)
        self.count = 0

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        slot = self.count % self.window
        self.k[slot], self.v[slot] = k, v
        self.count += 1

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Stored keys and values, oldest first."""
        n = min(self.count, self.window)
        if self.count <= self.window:
            return self.k[:n], self.v[:n]
        start = self.count % self.window
        order = torch.cat([torch.arange(start, self.window), torch.arange(0, start)])
        return self.k[order], self.v[order]


def decode_with_cache(q_seq: torch.Tensor, k_seq: torch.Tensor, v_seq: torch.Tensor, window: int) -> torch.Tensor:
    """One-head RoPE attention, one token at a time, with a rolling cache.

    The key is rotated by its own position before it is cached. Its angle then never has to be
    recomputed, and the score with a later query depends on the position difference only. If we
    cached unrotated keys we would have to rotate them again at every step, using positions
    relative to the current query, which is more work and easy to get wrong.
    """
    T, d = q_seq.shape
    cache = RollingCache(window, d)
    outs = []
    for t in range(T):
        pos = torch.tensor([float(t)])
        q = apply_rope(q_seq[t:t + 1], pos)[0]
        cache.append(apply_rope(k_seq[t:t + 1], pos)[0], v_seq[t])
        keys, values = cache.get()
        w = torch.softmax(keys @ q / math.sqrt(d), dim=0)
        outs.append(w @ values)
    return torch.stack(outs)


def full_window_attention(q_seq: torch.Tensor, k_seq: torch.Tensor, v_seq: torch.Tensor, window: int) -> torch.Tensor:
    """Reference: all positions at once, with the sliding-window mask."""
    T, d = q_seq.shape
    pos = torch.arange(T, dtype=torch.float32)
    q, k = apply_rope(q_seq, pos), apply_rope(k_seq, pos)
    scores = (q @ k.T / math.sqrt(d)).masked_fill(~causal_mask(T, window), float("-inf"))
    return torch.softmax(scores, dim=-1) @ v_seq

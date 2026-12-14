"""Sparse Transformer attention patterns (chapter 12.10, Step 5b).

Masks are boolean (n, n) matrices where True means "query i may attend to key j". All are causal.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def dense_mask(n: int) -> torch.Tensor:
    return torch.tril(torch.ones(n, n, dtype=torch.bool))


def banded_mask(n: int, window: int) -> torch.Tensor:
    """Each position sees itself and the window-1 positions before it (the sliding window of 12.10)."""
    i = torch.arange(n)[:, None]
    j = torch.arange(n)[None, :]
    return (j <= i) & (i - j < window)


def strided_mask(n: int, stride: int) -> torch.Tensor:
    """Sparse Transformer 'strided' pattern: the previous `stride` positions plus every stride-th position back."""
    i = torch.arange(n)[:, None]
    j = torch.arange(n)[None, :]
    return (j <= i) & ((i - j < stride) | ((i - j) % stride == 0))


def fixed_mask(n: int, stride: int, summary: int = 1) -> torch.Tensor:
    """Sparse Transformer 'fixed' pattern: the whole current block of `stride` positions, plus the last `summary`
    positions of every earlier block (the "summary columns" that carry a block's information forward)."""
    i = torch.arange(n)[:, None]
    j = torch.arange(n)[None, :]
    same_block = (i // stride) == (j // stride)
    summary_col = (j % stride) >= stride - summary
    return (j <= i) & (same_block | summary_col)


def strided_pairs_formula(n: int, stride: int) -> int:
    """Attended pairs of `strided_mask`: for query i, min(i + 1, stride) local keys and floor(i / stride) strided ones."""
    return sum(min(i + 1, stride) + i // stride for i in range(n))


def reach_of_last_token(masks: list[torch.Tensor]) -> int:
    """How many input positions the last output can depend on through a stack of layers (one mask per layer)."""
    n = masks[0].shape[0]
    reach = torch.zeros(n)
    reach[n - 1] = 1.0
    for m in reversed(masks):  # walk from the top layer down: whom do the reachable positions attend to?
        reach = ((reach @ m.float()) > 0).float()
    return int(reach.sum().item())


def masked_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Attention written out with an explicit -inf mask, for checking."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    return torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1) @ v


def sdpa_with_mask(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The same through PyTorch's fused attention, which takes a boolean mask."""
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

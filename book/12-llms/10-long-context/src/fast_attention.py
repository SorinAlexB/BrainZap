"""Faster attention for chapter 12.10: tiled exact attention with an online softmax (the idea of
FlashAttention) and kernelized linear attention with a causal prefix-sum form."""
from __future__ import annotations

import math

import torch
from torch import nn


def tiled_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block: int = 16, causal: bool = False,
                    return_stats: bool = False):
    """Exact softmax attention, computed over key blocks with a running max m and normaliser l.

    q (..., Tq, d), k (..., Tk, d), v (..., Tk, dv). The (Tq, Tk) score matrix is never formed: only
    (Tq, block) pieces exist at any time. With causal=True query i sees keys j <= i (Tq must equal Tk)."""
    Tq, Tk, d = q.shape[-2], k.shape[-2], q.shape[-1]
    if causal and Tq != Tk:
        raise ValueError("causal tiling assumes equal query and key lengths")
    m = q.new_full(q.shape[:-1], float("-inf"))              # running max of scores, (..., Tq)
    l = q.new_zeros(q.shape[:-1])                           # running sum of exp(score - m)
    acc = q.new_zeros(*q.shape[:-1], v.shape[-1])            # running sum of exp(score - m) * v
    rows = torch.arange(Tq)
    peak = 0
    for start in range(0, Tk, block):
        kb, vb = k[..., start:start + block, :], v[..., start:start + block, :]
        s = q @ kb.transpose(-2, -1) / math.sqrt(d)          # (..., Tq, block)
        peak = max(peak, s.shape[-1] * s.shape[-2])
        if causal:
            cols = torch.arange(start, start + kb.shape[-2])
            s = s.masked_fill(cols[None, :] > rows[:, None], float("-inf"))
        m_new = torch.maximum(m, s.amax(-1))
        # a row with every score so far masked has m_new = -inf; use 0 as the reference so exp gives 0, not nan
        ref = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
        scale = torch.exp(m - ref)                           # rescales what was accumulated under the old max
        p = torch.exp(s - ref[..., None])
        l = l * scale + p.sum(-1)
        acc = acc * scale[..., None] + p @ vb
        m = m_new
    out = acc / l[..., None]
    return (out, peak) if return_stats else out


def elu_feature(x: torch.Tensor) -> torch.Tensor:
    """phi(x) = elu(x) + 1, positive, as in Katharopoulos et al. (2020)."""
    return nn.functional.elu(x) + 1.0


def linear_attention(q, k, v, causal: bool = False, feature=elu_feature, eps: float = 1e-9):
    """Parallel form. Non-causal: phi(q) (phi(k)^T v) / (phi(q) . sum phi(k)): cost O(n d dv), no n x n matrix.
    Causal: the (n, n) lower-triangular weights phi(q_i).phi(k_j) normalised per row (used for checking)."""
    fq, fk = feature(q), feature(k)
    if not causal:
        kv = fk.transpose(-2, -1) @ v                        # (..., d, dv)
        z = fk.sum(-2)                                       # (..., d)
        return (fq @ kv) / ((fq * z[..., None, :]).sum(-1, keepdim=True) + eps)
    w = (fq @ fk.transpose(-2, -1)).tril()
    return (w @ v) / (w.sum(-1, keepdim=True) + eps)


def linear_attention_recurrent(q, k, v, feature=elu_feature, eps: float = 1e-9):
    """Causal form as a recurrence with a fixed-size state: S_t = S_{t-1} + phi(k_t) v_t^T, z_t = z_{t-1} + phi(k_t),
    output_t = phi(q_t) S_t / (phi(q_t) . z_t). Memory per step does not grow with t."""
    fq, fk = feature(q), feature(k)
    S = q.new_zeros(*q.shape[:-2], q.shape[-1], v.shape[-1])
    z = q.new_zeros(*q.shape[:-2], q.shape[-1])
    outs = []
    for t in range(q.shape[-2]):
        S = S + fk[..., t, :, None] * v[..., t, None, :]
        z = z + fk[..., t, :]
        num = (fq[..., t, None, :] @ S).squeeze(-2)
        outs.append(num / ((fq[..., t, :] * z).sum(-1, keepdim=True) + eps))
    return torch.stack(outs, dim=-2)


def softmax_attention(q, k, v, causal: bool = True):
    return nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)


def flops_softmax(n: int, d: int) -> int:
    return 4 * n * n * d


def flops_linear(n: int, d: int) -> int:
    """phi(K)^T V costs 2 n d d, the read-out phi(Q) S another 2 n d d."""
    return 4 * n * d * d


# ----------------------------------------------------------------------------
# Swapping the attention of the chapter's rotary GPT
# ----------------------------------------------------------------------------

from long_context import RopeAttention, RopeConfig, RopeGPT, apply_rope  # noqa: E402


class LinearRopeAttention(RopeAttention):
    """Same weights as RopeAttention, but the softmax is replaced by the causal linear-attention rule.
    Positions still enter through the rotation of q and k (applied before the feature map)."""

    def forward(self, x, positions, scale: float = 1.0):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q = apply_rope(q, positions, self.cfg.base, scale)
        k = apply_rope(k, positions, self.cfg.base, scale)
        out = linear_attention(q, k, v, causal=True)
        return self.out(out.transpose(1, 2).reshape(B, T, D))


def make_linear_gpt(cfg: RopeConfig) -> RopeGPT:
    model = RopeGPT(cfg)
    for blk in model.blocks:
        blk.attn = LinearRopeAttention(cfg)
    return model

"""Perceiver and Perceiver IO (chapter 10.7): a fixed set of M latent vectors reads N inputs by cross-attention.

Cross-attention from M latents to N inputs costs O(N*M); self-attention among the latents costs O(M^2) and does not
depend on N at all, so the input can be a whole image's pixels or a long audio clip.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Attention(nn.Module):
    """Multi-head attention with separate query and key/value inputs (cross-attention when they differ)."""

    def __init__(self, d_q: int, d_kv: int, dim: int, heads: int = 4, d_out: int | None = None):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(d_q, dim)
        self.k = nn.Linear(d_kv, dim)
        self.v = nn.Linear(d_kv, dim)
        self.out = nn.Linear(dim, d_out or dim)

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, nq, _ = queries.shape
        split = lambda t: t.view(b, -1, self.heads, t.shape[-1] // self.heads).transpose(1, 2)
        o = F.scaled_dot_product_attention(split(self.q(queries)), split(self.k(context)), split(self.v(context)))
        return self.out(o.transpose(1, 2).reshape(b, nq, -1))


class Block(nn.Module):
    """Pre-norm attention block with a residual connection and an MLP."""

    def __init__(self, dim: int, d_ctx: int | None = None, heads: int = 4):
        super().__init__()
        self.cross = d_ctx is not None
        self.norm_q, self.norm_m = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(d_ctx) if self.cross else None
        self.attn = Attention(dim, d_ctx or dim, dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm_q(x)
        x = x + self.attn(h, self.norm_kv(ctx) if self.cross else h)
        return x + self.mlp(self.norm_m(x))


class Perceiver(nn.Module):
    """M learned latents; one cross-attention reads the N inputs, then n_self self-attention blocks refine the latents.
    Output: (batch, M, dim), whatever N is."""

    def __init__(self, d_input: int, n_latents: int = 32, dim: int = 64, n_self: int = 2, heads: int = 4):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(n_latents, dim) * 0.02)
        self.read = Block(dim, d_input, heads)
        self.process = nn.ModuleList([Block(dim, None, heads) for _ in range(n_self)])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        z = self.latents.expand(inputs.shape[0], -1, -1)
        z = self.read(z, inputs)
        for blk in self.process:
            z = blk(z)
        return z


class PerceiverIO(nn.Module):
    """Perceiver encoder plus a decoder: any number of output queries cross-attend to the latents."""

    def __init__(self, d_input: int, d_query: int, d_out: int, n_latents: int = 32, dim: int = 64, n_self: int = 2, heads: int = 4):
        super().__init__()
        self.encoder = Perceiver(d_input, n_latents, dim, n_self, heads)
        self.decode = Attention(d_query, dim, dim, heads, d_out)

    def forward(self, inputs: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        return self.decode(queries, self.encoder(inputs))


def perceiver_macs(n_inputs: int, d_input: int, n_latents: int, dim: int, n_self: int) -> int:
    """Multiplies of the attention parts (projections and attention matrices, not the MLPs or norms).

    read:    q on M latents (dim^2), k and v on N inputs (d_input * dim each), two attention products (2*M*N*dim), output (dim^2)
    process: each block 4*M*dim^2 + 2*M^2*dim"""
    m, d = n_latents, dim
    read = m * d * d + 2 * n_inputs * d_input * d + 2 * m * n_inputs * d + m * d * d
    process = n_self * (4 * m * d * d + 2 * m * m * d)
    return read + process


def full_attention_macs(n: int, dim: int) -> int:
    """Self-attention directly on N inputs of width dim: 4 projections plus 2 n^2 dim."""
    return 4 * n * dim * dim + 2 * n * n * dim


def fourier_positions(n_side: int, n_bands: int = 4) -> torch.Tensor:
    """Fourier position features of an n_side x n_side grid: [x, y, sin/cos(pi * 2^k * x), ... ] per pixel (N, 2 + 4*bands)."""
    ax = torch.linspace(-1, 1, n_side)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    pos = torch.stack([xx, yy], -1).reshape(-1, 2)
    feats = [pos]
    for k in range(n_bands):
        f = torch.pi * 2 ** k * pos
        feats += [f.sin(), f.cos()]
    return torch.cat(feats, -1)

"""Long-context building blocks for chapter 12.10.

Positional encodings (sinusoidal, rotary, ALiBi), position interpolation,
sliding-window masks, cost and memory arithmetic for attention and the KV
cache, and a tiny rotary GPT that can use a sliding window.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

# ----------------------------------------------------------------------------
# Positional encodings
# ----------------------------------------------------------------------------


def sinusoidal_encoding(n_positions: int, d_model: int, base: float = 10000.0) -> torch.Tensor:
    """Sinusoidal table of Vaswani et al. (2017): sin and cos of pos / base^(2i/d), shape (n, d)."""
    if d_model % 2:
        raise ValueError("d_model must be even")
    pos = torch.arange(n_positions, dtype=torch.float64)[:, None]
    freq = base ** (-torch.arange(0, d_model, 2, dtype=torch.float64) / d_model)
    table = torch.zeros(n_positions, d_model, dtype=torch.float64)
    table[:, 0::2] = torch.sin(pos * freq)
    table[:, 1::2] = torch.cos(pos * freq)
    return table.float()


def rope_frequencies(d_head: int, base: float = 10000.0) -> torch.Tensor:
    """The d_head/2 rotation speeds theta_i = base^(-2i/d_head), in radians per position."""
    if d_head % 2:
        raise ValueError("d_head must be even")
    return base ** (-torch.arange(0, d_head, 2, dtype=torch.float64) / d_head)


def rope_wavelengths(d_head: int, base: float = 10000.0) -> torch.Tensor:
    """Positions needed for one full turn of each rotating pair: 2 pi / theta_i."""
    return 2 * math.pi / rope_frequencies(d_head, base)


def apply_rope(x: torch.Tensor, positions: torch.Tensor, base: float = 10000.0, scale: float = 1.0) -> torch.Tensor:
    """Rotate each consecutive pair (x[2i], x[2i+1]) of the last dimension by the angle scale * pos * theta_i.

    x has shape (..., T, d_head) and positions has shape (T,). With scale < 1 this is position
    interpolation: the model sees positions scale * pos, which stay inside the range seen in training.
    """
    d = x.shape[-1]
    theta = rope_frequencies(d, base).to(x.dtype)
    angle = (scale * positions.to(x.dtype))[:, None] * theta[None, :]          # (T, d/2)
    cos, sin = torch.cos(angle), torch.sin(angle)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def alibi_slopes(n_heads: int) -> torch.Tensor:
    """Head slopes of Press et al. (2022) for n_heads a power of two: 2^(-8/n), 2^(-16/n), ..."""
    if n_heads & (n_heads - 1):
        raise ValueError("this sketch handles powers of two only")
    start = 2.0 ** (-8.0 / n_heads)
    return start ** torch.arange(1, n_heads + 1, dtype=torch.float64)


def alibi_bias(T: int, n_heads: int) -> torch.Tensor:
    """Additive attention bias -slope * (i - j) for j <= i, shape (heads, T, T); future entries are 0 (mask them separately)."""
    dist = (torch.arange(T)[:, None] - torch.arange(T)[None, :]).clamp(min=0).double()
    return (-alibi_slopes(n_heads)[:, None, None] * dist[None]).float()


# ----------------------------------------------------------------------------
# Masks and receptive fields
# ----------------------------------------------------------------------------


def causal_mask(T: int, window: int | None = None) -> torch.Tensor:
    """Boolean (T, T) matrix, True where query i may attend to key j: j <= i and, with a window, i - j < window."""
    i = torch.arange(T)[:, None]
    j = torch.arange(T)[None, :]
    allowed = j <= i
    if window is not None:
        allowed = allowed & (i - j < window)
    return allowed


def receptive_field(window: int, n_layers: int) -> int:
    """Largest distance (in tokens back) that information can travel through n_layers of window attention."""
    return n_layers * (window - 1)


# ----------------------------------------------------------------------------
# Cost and memory arithmetic
# ----------------------------------------------------------------------------


def attention_flops(n: int, d_model: int, window: int | None = None) -> float:
    """FLOPs of the two matrix products inside one attention layer (QK^T and weights @ V).

    Counts every multiply-add as 2 FLOPs and, for full attention, all n*n score entries
    (the usual accounting; a causal kernel can skip half). With a window, n*min(window, n) entries.
    """
    entries = n * n if window is None else n * min(window, n)
    return 4.0 * entries * d_model


def dense_layer_flops(n: int, d_model: int) -> float:
    """FLOPs of one block's matrix multiplications that do not look across tokens: 4 attention projections
    (2*n*d*d each) and the 4d-wide feed-forward (2 matrices, 2*n*d*4d each) = 24 n d^2."""
    return 24.0 * n * d_model ** 2


def crossover_length(d_model: int) -> float:
    """Sequence length at which full-attention FLOPs equal the other matmuls of the block: 4 n^2 d = 24 n d^2, n = 6d."""
    return 6.0 * d_model


def score_matrix_bytes(n: int, n_heads: int, bytes_per_value: int = 2) -> int:
    """Memory to hold all attention scores of one layer if they are materialised: heads * n * n values."""
    return n_heads * n * n * bytes_per_value


def kv_cache_bytes(n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int,
                   batch: int = 1, bytes_per_value: int = 2) -> int:
    """Bytes of the key and value cache: 2 (K and V) * layers * kv_heads * head_dim * seq_len * batch * bytes."""
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * batch * bytes_per_value


def softmax_weight_on_match(margin: float, n_keys: int) -> float:
    """Attention weight on one key whose score is `margin` above n_keys - 1 equal distractors."""
    return math.exp(margin) / (math.exp(margin) + n_keys - 1)


def margin_for_weight(target: float, n_keys: int) -> float:
    """Score margin needed for the matching key to get attention weight `target` among n_keys keys."""
    return math.log(target / (1 - target) * (n_keys - 1))


# ----------------------------------------------------------------------------
# A tiny rotary GPT
# ----------------------------------------------------------------------------


@dataclass
class RopeConfig:
    vocab_size: int
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    window: int | None = None          # sliding-window size, None = full causal attention
    base: float = 10000.0


class RopeAttention(nn.Module):
    """Causal multi-head attention with rotary positions and an optional sliding window."""

    def __init__(self, cfg: RopeConfig):
        super().__init__()
        self.cfg = cfg
        self.h, self.dh = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)     # each (B, h, T, dh)
        q = apply_rope(q, positions, self.cfg.base, scale)
        k = apply_rope(k, positions, self.cfg.base, scale)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)
        scores = scores.masked_fill(~causal_mask(T, self.cfg.window), float("-inf"))
        out = torch.softmax(scores, dim=-1) @ v
        return self.out(out.transpose(1, 2).reshape(B, T, D))


class RopeBlock(nn.Module):
    def __init__(self, cfg: RopeConfig):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.attn = RopeAttention(cfg)
        self.ff = nn.Sequential(nn.Linear(cfg.d_model, 4 * cfg.d_model), nn.GELU(), nn.Linear(4 * cfg.d_model, cfg.d_model))

    def forward(self, x, positions, scale=1.0):
        x = x + self.attn(self.ln1(x), positions, scale)
        return x + self.ff(self.ln2(x))


class RopeGPT(nn.Module):
    """A GPT with no position embedding table: positions enter only through the rotation of q and k,
    so the model accepts any sequence length. `pos_scale` < 1 applies position interpolation at run time."""

    def __init__(self, cfg: RopeConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(RopeBlock(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.pos_scale = 1.0

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, embeds: torch.Tensor | None = None):
        """idx (B, T) -> logits (B, T, V); with targets also the mean cross-entropy.
        `embeds` replaces the token embeddings (used to measure which inputs influence an output)."""
        x = self.tok(idx) if embeds is None else embeds
        positions = torch.arange(x.shape[1])
        for blk in self.blocks:
            x = blk(x, positions, self.pos_scale)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        return logits, nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())


def train_rope_gpt(model: RopeGPT, data: torch.Tensor, context: int, steps: int, batch_size: int = 32,
                   lr: float = 3e-3, seed: int = 0) -> list[float]:
    """AdamW with a short linear warmup, then constant lr; windows of length `context`. Returns the loss history."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history = []
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * min(1.0, (step + 1) / 30)
        ix = torch.randint(0, len(data) - context - 1, (batch_size,), generator=g)
        x = torch.stack([data[i:i + context] for i in ix])
        y = torch.stack([data[i + 1:i + context + 1] for i in ix])
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append(loss.item())
    return history


@torch.no_grad()
def loss_by_position(model: RopeGPT, data: torch.Tensor, length: int, n_windows: int = 64, seed: int = 5) -> torch.Tensor:
    """Mean cross-entropy at each of `length` positions, over random windows of `data`. Shape (length,)."""
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(0, len(data) - length - 1, (n_windows,), generator=g)
    x = torch.stack([data[i:i + length] for i in ix])
    y = torch.stack([data[i + 1:i + length + 1] for i in ix])
    model.eval()
    logits, _ = model(x)
    nll = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(n_windows, length)
    model.train()
    return nll.mean(0)


def influence_by_distance(model: RopeGPT, seq_len: int, seed: int = 0) -> torch.Tensor:
    """For the LAST position's output, the size of the gradient with respect to the input embedding at each
    earlier position. Entry j is the influence of the token j steps back (j = 0 is the last token itself)."""
    torch.manual_seed(seed)
    model.eval()
    emb = torch.randn(1, seq_len, model.cfg.d_model, requires_grad=True)
    logits, _ = model(torch.zeros(1, seq_len, dtype=torch.long), embeds=emb)
    logits[0, -1].sum().backward()
    model.train()
    return emb.grad[0].norm(dim=-1).flip(0)

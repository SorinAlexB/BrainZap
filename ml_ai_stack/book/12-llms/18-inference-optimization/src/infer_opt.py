"""Inference optimisations for a small GPT, chapter 12.18.

Three ideas, each written out:
- a key-value (KV) cache, so each new token costs one position of work, not the whole prefix;
- symmetric integer quantization of weights (per tensor or per output channel);
- speculative decoding (Leviathan et al. 2023): a cheap draft proposes tokens, the target
  verifies them in one pass, and a rejection rule keeps the target's exact distribution.

The model is the pre-norm GPT of chapter 12.7, with attention that can read and extend a cache.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------- tokenizer and model

class CharTokenizer:
    """Maps each distinct character of a text to an id."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.chars[int(i)] for i in ids)


@dataclass
class GPTConfig:
    vocab_size: int
    context_length: int = 64
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2


# One layer's cache: keys and values of every position seen so far, each (B, heads, T_past, d_head).
LayerCache = tuple[torch.Tensor, torch.Tensor]


class CachedAttention(nn.Module):
    """Causal multi-head attention that can append to and read from a KV cache."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.h, self.dh = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.W_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None) -> tuple[torch.Tensor, LayerCache]:
        B, T, D = x.shape
        split = lambda t: t.view(B, T, self.h, self.dh).transpose(1, 2)      # (B, h, T, dh)
        q, k, v = split(self.W_q(x)), split(self.W_k(x)), split(self.W_v(x))
        if cache is not None:                                                # prepend the past
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        past = k.shape[2] - T                                                # positions already cached
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)                # (B, h, T, past + T)
        # query i sits at absolute position past + i and may see keys 0 .. past + i
        future = torch.arange(past + T)[None, :] > (past + torch.arange(T))[:, None]
        weights = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(B, T, D)
        return self.out_proj(out), (k, v)


class Block(nn.Module):
    """Pre-norm block: x + Attn(LN(x)), then x + FF(LN(x))."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        d = cfg.d_model
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CachedAttention(cfg)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, cache: LayerCache | None = None) -> tuple[torch.Tensor, LayerCache]:
        a, new_cache = self.attn(self.ln1(x), cache)
        x = x + a
        return x + self.ff(self.ln2(x)), new_cache


class CachedGPT(nn.Module):
    """GPT-2-style decoder whose forward pass accepts and returns a per-layer KV cache."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        self.head.weight = self.tok_emb.weight                               # weight tying

    def forward(self, idx: torch.Tensor, cache: list[LayerCache] | None = None
                ) -> tuple[torch.Tensor, list[LayerCache]]:
        """idx: (B, T) new token ids. Returns logits (B, T, V) and the extended cache."""
        past = 0 if cache is None else cache[0][0].shape[2]
        T = idx.shape[1]
        if past + T > self.cfg.context_length:
            raise ValueError("sequence longer than context_length")
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(past, past + T))
        new_cache = []
        for i, block in enumerate(self.blocks):
            x, c = block(x, None if cache is None else cache[i])
            new_cache.append(c)
        return self.head(self.ln_f(x)), new_cache


def count_parameters(model: nn.Module) -> int:
    """Distinct parameters (tied weights counted once)."""
    return sum(p.numel() for p in model.parameters())


def train_lm(model: CachedGPT, data: torch.Tensor, steps: int, batch_size: int = 32, lr: float = 3e-3,
             seed: int = 0) -> list[float]:
    """Next-token training on random windows with AdamW and a cosine learning rate."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 10)
    T = model.cfg.context_length
    losses = []
    model.train()
    for _ in range(steps):
        ix = torch.randint(0, len(data) - T - 1, (batch_size,), generator=g)
        x = torch.stack([data[i:i + T] for i in ix])
        y = torch.stack([data[i + 1:i + T + 1] for i in ix])
        logits, _ = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    model.eval()
    return losses


@torch.no_grad()
def eval_loss(model: CachedGPT, data: torch.Tensor, n_windows: int = 256, seed: int = 123) -> float:
    """Mean next-token cross-entropy (nats) on a fixed set of random windows."""
    g = torch.Generator().manual_seed(seed)
    T = model.cfg.context_length
    ix = torch.randint(0, len(data) - T - 1, (n_windows,), generator=g)
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    logits, _ = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()


# ---------------------------------------------------------------- generation with and without a cache

@torch.no_grad()
def greedy_no_cache(model: CachedGPT, prompt: list[int], n_new: int) -> tuple[list[int], int]:
    """Greedy decoding that re-runs the whole sequence every step.

    Returns the tokens and the number of token positions pushed through the network.
    """
    seq, work = list(prompt), 0
    for _ in range(n_new):
        logits, _ = model(torch.tensor([seq]))
        work += len(seq)
        seq.append(int(logits[0, -1].argmax()))
    return seq, work


@torch.no_grad()
def greedy_with_cache(model: CachedGPT, prompt: list[int], n_new: int) -> tuple[list[int], int]:
    """Greedy decoding with a KV cache: prefill the prompt once, then one position per step."""
    seq = list(prompt)
    logits, cache = model(torch.tensor([seq]))                               # prefill
    work = len(seq)
    for step in range(n_new):
        seq.append(int(logits[0, -1].argmax()))
        if step == n_new - 1:
            break
        logits, cache = model(torch.tensor([[seq[-1]]]), cache)              # decode one token
        work += 1
    return seq, work


def kv_cache_bytes(n_layers: int, n_kv_heads: int, d_head: int, seq_len: int, batch: int = 1,
                   bytes_per_value: int = 2) -> int:
    """Memory of a KV cache: keys and values for every layer, KV head, position and sequence."""
    return 2 * n_layers * n_kv_heads * d_head * seq_len * batch * bytes_per_value


# ---------------------------------------------------------------- quantization

def quantize_symmetric(w: torch.Tensor, bits: int = 8, per_channel: bool = True
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Absmax symmetric quantization to signed integers in [-(2^(b-1) - 1), 2^(b-1) - 1].

    per_channel=True uses one scale per row (output channel of an nn.Linear weight).
    Returns integer codes (int8 storage) and the float scales, with w ≈ codes * scale.
    """
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        absmax = w.abs().amax(dim=1, keepdim=True)
    else:
        absmax = w.abs().max().reshape(1, 1)
    scale = absmax.clamp(min=1e-12) / qmax
    codes = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return codes, scale


def dequantize(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Back to floats: codes * scale."""
    return codes.float() * scale


def quantize_model(model: nn.Module, bits: int = 8, per_channel: bool = True) -> tuple[nn.Module, int]:
    """Copy of the model with every 2-D weight replaced by its quantize-dequantize value.

    Returns the copy and the bytes its quantized weights would need: one byte per code for
    8 bits (half a byte for 4 bits, two codes packed per byte) plus 4 bytes per float32 scale.
    1-D parameters (biases, LayerNorm) stay in float32 and are counted at 4 bytes each.
    """
    q_model = copy.deepcopy(model)
    total = 0
    with torch.no_grad():
        for p in q_model.parameters():                                       # tied weights appear once
            if p.dim() == 2:
                codes, scale = quantize_symmetric(p, bits, per_channel)
                p.copy_(dequantize(codes, scale))
                total += math.ceil(p.numel() * bits / 8) + 4 * scale.numel()
            else:
                total += 4 * p.numel()
    return q_model, total


# ---------------------------------------------------------------- speculative decoding

def acceptance_rate(p: np.ndarray, q: np.ndarray) -> float:
    """Probability that a draft token x ~ q is accepted against target p: Σ min(p, q) = 1 − TV(p, q)."""
    return float(np.minimum(p, q).sum())


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    """Mean tokens produced per target pass with gamma drafts, if each is accepted independently with prob alpha."""
    if alpha == 1.0:
        return gamma + 1.0
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def verify_token(p: np.ndarray, q: np.ndarray, x: int, rng: np.random.Generator) -> tuple[bool, int]:
    """Accept draft x ~ q with probability min(1, p[x] / q[x]); otherwise resample from max(0, p − q).

    Returns (accepted, token). The token is distributed exactly as p.
    """
    if rng.random() < min(1.0, p[x] / q[x]):
        return True, x
    residual = np.maximum(p - q, 0.0)
    residual /= residual.sum()
    return False, int(rng.choice(len(p), p=residual))


def speculative_step(target_fn: Callable[[list[int]], np.ndarray], draft_fn: Callable[[list[int]], np.ndarray],
                     seq: list[int], gamma: int, rng: np.random.Generator) -> list[int]:
    """One round: the draft proposes gamma tokens, the target scores them all in one call.

    draft_fn(seq) is the draft's next-token distribution after seq.
    target_fn(seq) returns the target's next-token distributions at the last gamma + 1
    positions of seq, shape (gamma + 1, V): row i is P(next | seq[:len(seq) - gamma + i]).
    Returns the new tokens (between 1 and gamma + 1 of them).
    """
    drafts, qs = [], []
    for _ in range(gamma):
        q = draft_fn(seq + drafts)
        drafts.append(int(rng.choice(len(q), p=q)))
        qs.append(q)
    ps = target_fn(seq + drafts)                                             # one target pass
    out = []
    for i in range(gamma):
        accepted, tok = verify_token(ps[i], qs[i], drafts[i], rng)
        out.append(tok)
        if not accepted:
            return out
    out.append(int(rng.choice(ps.shape[1], p=ps[gamma])))                    # bonus token: all accepted
    return out


def speculative_generate(target_fn, draft_fn, prompt: Sequence[int], n_new: int, gamma: int,
                         rng: np.random.Generator) -> tuple[list[int], int]:
    """Generate at least n_new tokens with speculative decoding; returns (sequence, target calls)."""
    seq, calls = list(prompt), 0
    while len(seq) - len(prompt) < n_new:
        seq += speculative_step(target_fn, draft_fn, seq, gamma, rng)
        calls += 1
    return seq[:len(prompt) + n_new], calls


def gpt_target_fn(model: CachedGPT, gamma: int, temperature: float = 1.0):
    """Wrap a GPT as target_fn: one forward pass, next-token probs at the last gamma + 1 positions."""
    @torch.no_grad()
    def fn(seq: list[int]) -> np.ndarray:
        logits, _ = model(torch.tensor([seq[-model.cfg.context_length:]]))
        probs = torch.softmax(logits[0, -(gamma + 1):].double() / temperature, dim=-1).numpy()
        return probs / probs.sum(axis=1, keepdims=True)
    return fn


def bigram_probs(data: Sequence[int], vocab_size: int, alpha: float = 0.1) -> np.ndarray:
    """Add-alpha bigram table: row a is P(next | previous = a). A very cheap draft model."""
    counts = np.full((vocab_size, vocab_size), alpha)
    np.add.at(counts, (np.asarray(data[:-1]), np.asarray(data[1:])), 1.0)
    return counts / counts.sum(axis=1, keepdims=True)

"""A tiny BERT-style encoder and masked-language-model training, chapter 12.3."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class BertConfig:
    vocab_size: int
    max_len: int = 12
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.0


class SelfAttention(nn.Module):
    """Bidirectional multi-head self-attention. Padding positions are never attended to."""

    def __init__(self, cfg: BertConfig):
        super().__init__()
        self.h, self.dh = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)  # each (B, h, T, dh)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)
        scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))  # hide [PAD] keys
        w = self.drop(torch.softmax(scores, dim=-1))
        return self.out((w @ v).transpose(1, 2).reshape(B, T, D))


class EncoderBlock(nn.Module):
    """Pre-norm Transformer block without a causal mask."""

    def __init__(self, cfg: BertConfig):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.attn = SelfAttention(cfg)
        self.ff = nn.Sequential(nn.Linear(cfg.d_model, 4 * cfg.d_model), nn.GELU(),
                                nn.Linear(4 * cfg.d_model, cfg.d_model), nn.Dropout(cfg.dropout))

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), pad_mask)
        return x + self.ff(self.ln2(x))


class Encoder(nn.Module):
    """Token + position embeddings and a stack of encoder blocks. Output: one vector per token."""

    def __init__(self, cfg: BertConfig, pad_id: int = 0):
        super().__init__()
        self.cfg, self.pad_id = cfg, pad_id
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.blocks = nn.ModuleList(EncoderBlock(cfg) for _ in range(cfg.n_layers))
        self.ln = nn.LayerNorm(cfg.d_model)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        pad_mask = ids == self.pad_id
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for b in self.blocks:
            x = b(x, pad_mask)
        return self.ln(x)


class MaskedLM(nn.Module):
    """Encoder + MLM head: a dense layer, GELU, LayerNorm, then logits tied to the token embeddings."""

    def __init__(self, cfg: BertConfig, pad_id: int = 0):
        super().__init__()
        self.encoder = Encoder(cfg, pad_id)
        self.transform = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.LayerNorm(cfg.d_model))
        self.bias = nn.Parameter(torch.zeros(cfg.vocab_size))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.transform(self.encoder(ids))
        return h @ self.encoder.tok.weight.T + self.bias  # (B, T, V)


def mask_tokens(ids: torch.Tensor, mask_id: int, vocab_size: int, special_ids: list[int],
                generator: torch.Generator, p: float = 0.15) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT masking. Choose each non-special token with probability p as a prediction target;
    of those, 80% become [MASK], 10% a random token, 10% stay unchanged.

    Random replacement ids are drawn from [len(special_ids), vocab_size), which assumes the
    special ids are exactly 0..len(special_ids)-1 (true for our vocabulary).

    Returns (corrupted ids, labels) where labels is -100 (ignored) except at chosen positions.
    """
    special = torch.zeros_like(ids, dtype=torch.bool)
    for s in special_ids:
        special |= ids == s
    chosen = (torch.rand(ids.shape, generator=generator) < p) & ~special
    labels = torch.where(chosen, ids, torch.full_like(ids, -100))
    r = torch.rand(ids.shape, generator=generator)
    corrupted = ids.clone()
    corrupted[chosen & (r < 0.8)] = mask_id
    random_pos = chosen & (r >= 0.8) & (r < 0.9)
    corrupted[random_pos] = torch.randint(len(special_ids), vocab_size, (int(random_pos.sum()),), generator=generator)
    return corrupted, labels


def mlm_loss(model: MaskedLM, corrupted: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on the chosen positions only (labels == -100 are ignored)."""
    logits = model(corrupted)
    return nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)


def train_mlm(model: MaskedLM, data: torch.Tensor, mask_id: int, special_ids: list[int], steps: int,
              batch: int = 64, lr: float = 2e-3, seed: int = 0) -> list[float]:
    """AdamW on the MLM loss with fresh random masks every step. Returns per-step losses."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    V = model.encoder.cfg.vocab_size
    losses = []
    for _ in range(steps):
        ids = data[torch.randint(0, len(data), (batch,), generator=g)]
        corrupted, labels = mask_tokens(ids, mask_id, V, special_ids, g)
        loss = mlm_loss(model, corrupted, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def mean_pool(hidden: torch.Tensor, ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """Average the token vectors of each sequence, ignoring padding."""
    keep = (ids != pad_id).unsqueeze(-1).float()
    return (hidden * keep).sum(1) / keep.sum(1).clamp(min=1)

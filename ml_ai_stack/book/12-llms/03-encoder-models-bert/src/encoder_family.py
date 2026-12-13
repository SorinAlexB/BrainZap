"""Members of the BERT family (chapter 12.3): ALBERT's factorised embedding and shared layers, ELECTRA's replaced-token
detection, and DeBERTa's disentangled attention. Built on the tiny encoder of bert_mini.py."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from bert_mini import BertConfig, EncoderBlock, MaskedLM, mask_tokens


# ---------------------------------------------------------------- ALBERT

def block_params(h: int) -> int:
    """Parameters of one bert_mini EncoderBlock with width h: attention 4h^2 + 4h, feed-forward 8h^2 + 5h, two LayerNorms 4h."""
    return 12 * h * h + 13 * h


def encoder_params(vocab: int, max_len: int, h: int, n_layers: int, e: int | None = None, shared: bool = False) -> int:
    """Parameters of the encoder: embeddings, optional projection E -> H, the blocks, the final LayerNorm.

    BERT (e = None): token and position embeddings in width h.
    ALBERT (e given): token and position embeddings in the smaller width e, then a linear map e -> h;
    shared = True reuses ONE block for all layers, so the block count in the formula is 1."""
    if e is None:
        emb = (vocab + max_len) * h
    else:
        emb = (vocab + max_len) * e + e * h + h
    return emb + (1 if shared else n_layers) * block_params(h) + 2 * h


class AlbertEncoder(nn.Module):
    """Embeddings of width e, projected up to h; one EncoderBlock applied n_layers times (shared) or n_layers blocks."""

    def __init__(self, cfg: BertConfig, e: int, shared: bool = True, pad_id: int = 0):
        super().__init__()
        self.cfg, self.pad_id, self.shared = cfg, pad_id, shared
        self.tok = nn.Embedding(cfg.vocab_size, e)
        self.pos = nn.Embedding(cfg.max_len, e)
        self.up = nn.Linear(e, cfg.d_model)
        self.blocks = nn.ModuleList(EncoderBlock(cfg) for _ in range(1 if shared else cfg.n_layers))
        self.ln = nn.LayerNorm(cfg.d_model)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        pad_mask = ids == self.pad_id
        x = self.up(self.tok(ids) + self.pos(torch.arange(ids.shape[1])))
        for i in range(self.cfg.n_layers):
            x = self.blocks[0 if self.shared else i](x, pad_mask)
        return self.ln(x)


class AlbertMLM(nn.Module):
    """AlbertEncoder plus an MLM head whose output matrix is the (tied) small embedding table."""

    def __init__(self, cfg: BertConfig, e: int, shared: bool = True, pad_id: int = 0):
        super().__init__()
        self.encoder = AlbertEncoder(cfg, e, shared, pad_id)
        self.transform = nn.Sequential(nn.Linear(cfg.d_model, e), nn.GELU(), nn.LayerNorm(e))
        self.bias = nn.Parameter(torch.zeros(cfg.vocab_size))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.transform(self.encoder(ids)) @ self.encoder.tok.weight.T + self.bias


# ---------------------------------------------------------------- ELECTRA

def electra_corrupt(ids: torch.Tensor, gen_logits: torch.Tensor, chosen: torch.Tensor, generator: torch.Generator):
    """Replace every chosen position by a token SAMPLED from the generator's distribution there.

    Returns (discriminator input, labels) where labels[i, j] = 1 exactly where the input differs from the original ids.
    A sampled token that happens to equal the original counts as original (label 0)."""
    probs = torch.softmax(gen_logits, dim=-1)
    sampled = torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=generator).view(ids.shape)
    corrupted = torch.where(chosen, sampled, ids)
    return corrupted, (corrupted != ids).float()


class Discriminator(nn.Module):
    """Encoder with a one-logit head per token: replaced or original?"""

    def __init__(self, cfg: BertConfig, pad_id: int = 0):
        super().__init__()
        from bert_mini import Encoder
        self.encoder = Encoder(cfg, pad_id)
        self.head = nn.Linear(cfg.d_model, 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(ids)).squeeze(-1)


def electra_losses(gen: MaskedLM, disc: Discriminator, ids: torch.Tensor, mask_id: int, special_ids: list[int],
                   g: torch.Generator, p: float = 0.15, disc_weight: float = 50.0):
    """One ELECTRA step's losses: generator MLM loss on the masked positions, discriminator BCE on EVERY real token.

    Returns (total, gen_loss, disc_loss, disc_accuracy, replaced_fraction)."""
    vocab = gen.encoder.cfg.vocab_size
    masked, labels = mask_tokens(ids, mask_id, vocab, special_ids, g, p)
    chosen = labels != -100
    logits = gen(masked)
    gen_loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)
    corrupted, replaced = electra_corrupt(ids, logits.detach(), chosen, g)
    real = torch.ones_like(ids, dtype=torch.bool)
    for s in special_ids:
        real &= ids != s
    d = disc(corrupted)
    disc_loss = F.binary_cross_entropy_with_logits(d[real], replaced[real])
    acc = ((d[real] > 0).float() == replaced[real]).float().mean()
    return gen_loss + disc_weight * disc_loss, gen_loss, disc_loss, acc, replaced[real].mean()


def train_electra(gen: MaskedLM, disc: Discriminator, data: torch.Tensor, mask_id: int, special_ids: list[int],
                  steps: int, batch: int = 64, lr: float = 2e-3, seed: int = 0):
    """Joint training of generator and discriminator; returns the list of (gen_loss, disc_loss, disc_acc)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(list(gen.parameters()) + list(disc.parameters()), lr=lr, weight_decay=0.01)
    hist = []
    for _ in range(steps):
        ids = data[torch.randint(0, len(data), (batch,), generator=g)]
        total, gl, dl, acc, _ = electra_losses(gen, disc, ids, mask_id, special_ids, g)
        opt.zero_grad(); total.backward(); opt.step()
        hist.append((gl.item(), dl.item(), acc.item()))
    return hist


# ---------------------------------------------------------------- DeBERTa

class DisentangledAttention(nn.Module):
    """Multi-head attention with separate content and relative-position streams (He et al. 2021).

    score(i, j) = [Qc_i . Kc_j  +  Qc_i . Kr_{d(i,j)}  +  Kc_j . Qr_{d(j,i)}] / sqrt(3 * head_dim)
                      content-to-content   content-to-position    position-to-content
    with d(i, j) = clip(i - j, -k, k - 1) + k the bucketed relative distance. There are no absolute position vectors."""

    def __init__(self, d_model: int, n_heads: int, max_rel: int = 4):
        super().__init__()
        self.h, self.dh, self.k = n_heads, d_model // n_heads, max_rel
        self.qc, self.kc, self.vc = (nn.Linear(d_model, d_model) for _ in range(3))
        self.qr, self.kr = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.rel = nn.Embedding(2 * max_rel, d_model)
        self.out = nn.Linear(d_model, d_model)

    def rel_index(self, t: int) -> torch.Tensor:
        i = torch.arange(t)
        return (i[:, None] - i[None, :]).clamp(-self.k, self.k - 1) + self.k          # (t, t): d(i, j)

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """The (B, h, T, T) attention scores before the softmax."""
        b, t, _ = x.shape
        split = lambda z: z.view(*z.shape[:-1], self.h, self.dh).transpose(-3, -2)
        qc, kc = split(self.qc(x)), split(self.kc(x))                                  # (B, h, T, dh)
        r = self.rel.weight
        qr, kr = split(self.qr(r)), split(self.kr(r))                                  # (h, 2k, dh)
        d = self.rel_index(t)
        c2c = qc @ kc.transpose(-2, -1)
        c2p = torch.gather(qc @ kr.transpose(-2, -1), -1, d.expand(b, self.h, t, t))   # [i, j] = Qc_i . Kr_{d(i,j)}
        p2c = torch.gather(kc @ qr.transpose(-2, -1), -1, d.expand(b, self.h, t, t)).transpose(-2, -1)   # [i, j] = Kc_j . Qr_{d(j,i)}
        return (c2c + c2p + p2c) / math.sqrt(3 * self.dh)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, dm = x.shape
        v = self.vc(x).view(b, t, self.h, self.dh).transpose(1, 2)
        w = torch.softmax(self.scores(x), dim=-1)
        return self.out((w @ v).transpose(1, 2).reshape(b, t, dm))

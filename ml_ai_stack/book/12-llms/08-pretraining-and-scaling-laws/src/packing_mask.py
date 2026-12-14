"""Packing without cross-contamination (chapter 12.8, Step 2b).

Packed rows hold several documents separated by an end-of-text token (EOT). With a plain
causal mask a token in document 2 attends to document 1 and its position id continues from
it. The fixes are a block-diagonal causal mask and position ids that restart after every EOT.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from pretrain_gpt import TinyGPT, param_groups
from scaling_laws import warmup_cosine


def document_ids(x: torch.Tensor, eot: int) -> torch.Tensor:
    """Document index of every position: it increases right AFTER an EOT, so the EOT ends its own document."""
    is_eot = (x == eot).long()
    return torch.cumsum(is_eot, dim=-1) - is_eot


def block_causal_mask(x: torch.Tensor, eot: int) -> torch.Tensor:
    """(B, T, T) bool, True where query i may attend to key j: same document AND j <= i."""
    doc = document_ids(x, eot)
    same = doc[:, :, None] == doc[:, None, :]
    T = x.shape[-1]
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    return same & causal


def reset_positions(x: torch.Tensor, eot: int) -> torch.Tensor:
    """Position ids that restart at 0 for the first token after each EOT."""
    T = x.shape[-1]
    pos = torch.arange(T).expand_as(x)
    doc = document_ids(x, eot)
    start = torch.zeros_like(x)
    for b in range(x.shape[0]):  # the index where each document starts
        for d in doc[b].unique():
            idx = (doc[b] == d).nonzero()[0, 0]
            start[b, doc[b] == d] = idx
    return pos - start


def packed_forward(model: TinyGPT, idx: torch.Tensor, eot: int, isolate: bool = True) -> torch.Tensor:
    """Logits of `model` with (isolate=True) a block-causal mask and reset positions, or the naive packing."""
    B, T = idx.shape
    if isolate:
        mask = block_causal_mask(idx, eot)[:, None]
        pos = reset_positions(idx, eot)
    else:
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))[None, None]
        pos = torch.arange(T).expand(B, T)
    x = model.tok(idx) + model.pos(pos)
    for blk in model.blocks:
        D = x.shape[-1]
        q, k, v = blk.qkv(blk.ln1(x)).view(B, T, 3, blk.h, D // blk.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + blk.proj(a.transpose(1, 2).reshape(B, T, D))
        x = x + blk.mlp(blk.ln2(x))
    return model.ln(x) @ model.tok.weight.T


def make_streams(text: str, val_frac: float = 0.1):
    """Split text into documents at blank lines; return (train stream, validation documents, vocab size incl. EOT)."""
    chars = sorted(set(text))
    index = {c: i for i, c in enumerate(chars)}
    eot = len(chars)
    docs = [[index[c] for c in d.strip()] for d in text.split("\n\n") if len(d.strip()) > 20]
    cut = int(len(docs) * (1 - val_frac))
    stream = torch.tensor([t for d in docs[:cut] for t in d + [eot]])
    return stream, [torch.tensor(d) for d in docs[cut:]], eot + 1


def train_packed(model: TinyGPT, stream: torch.Tensor, eot: int, steps: int, isolate: bool, batch: int = 32,
                 peak_lr: float = 1e-2, seed: int = 0) -> list[float]:
    """Train on random windows of the packed stream. Both variants see identical batches."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=peak_lr, betas=(0.9, 0.95))
    T = model.cfg.context
    losses = []
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = warmup_cosine(step, steps, peak_lr, 30)
        i = torch.randint(0, len(stream) - T - 1, (batch,), generator=g)
        x = torch.stack([stream[j:j + T] for j in i.tolist()])
        y = torch.stack([stream[j + 1:j + T + 1] for j in i.tolist()])
        logits = packed_forward(model, x, eot, isolate)
        target = y.clone()
        if isolate:
            target[x == eot] = -100  # the token after an EOT belongs to a different document: no target
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def single_document_loss(model: TinyGPT, docs: list[torch.Tensor], eot: int, isolate: bool = True,
                         prefix_eot: bool = False) -> float:
    """Mean next-token loss when each document is fed alone, from position 0 (what a user prompt looks like).

    With prefix_eot the document is preceded by one EOT, as a packed document always is in naive training.
    The scored targets are the same either way: every token of the document except its first.
    """
    model.eval()
    total, n = 0.0, 0
    for d in docs:
        d = d[: model.cfg.context]
        x = torch.cat([torch.tensor([eot]), d[:-1]]) if prefix_eot else d[:-1]
        logits = packed_forward(model, x[None], eot, isolate)[0]
        start = 1 if prefix_eot else 0
        total += F.cross_entropy(logits[start:], d[1:], reduction="sum").item()
        n += len(d) - 1
    model.train()
    return total / n

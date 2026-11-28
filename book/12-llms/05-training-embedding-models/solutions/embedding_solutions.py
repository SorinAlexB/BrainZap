"""Solutions for chapter 12.5 exercises.

Exercise 5 (chapter test set of 1,000 pairs, 200 steps, batch 64, seed 0, d_model 64): the ranking loss reaches
recall@1 = 0.979 and the triplet loss with one random negative per anchor reaches 0.581. A triplet has one
negative, which is almost always an easy one from another topic, and once it is farther away than the positive
by the margin the triplet contributes zero gradient. The ranking loss gives every anchor B - 1 negatives and
weights each by how confusable it is (gradient p_ij / (B T)), so the few hard ones keep driving learning.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from contrastive_embed import (SentenceEncoder, embed, info_nce, recall_at_k, triplet_loss)


def loss_from_table(S, T: float) -> float:
    """Exercise 1. Mean over rows of -log softmax(S[i] / T)[i], with a stable log-sum-exp."""
    S = np.asarray(S, dtype=np.float64) / T
    m = S.max(axis=1, keepdims=True)
    lse = (m + np.log(np.exp(S - m).sum(axis=1, keepdims=True))).ravel()
    return float((lse - np.diag(S)).mean())


def duplicate_floor(B: int, k: int) -> float:
    """Exercise 2. Minimum extra loss per batch from one anchor whose positive appears k times:
    the best the row can do is split the probability evenly, -log(1/k) = ln k, averaged over B rows."""
    return math.log(k) / B


def recall_at_k_ties(queries: torch.Tensor, docs: torch.Tensor, k: int, mode: str = "pessimistic") -> float:
    """Exercise 3. Row i's correct document is docs[i].

    optimistic: rank = 1 + number of documents strictly better (a tie counts in the query's favour).
    pessimistic: rank = number of documents at least as good, including the correct one.
    On identical embeddings every score ties, so optimistic recall@1 is 1.0 for a model that has learned
    nothing, while pessimistic recall@1 is 0 (for N > 1): only the pessimistic number is honest.
    """
    sims = queries @ docs.T
    own = sims.diag().unsqueeze(1)
    if mode == "optimistic":
        rank = 1 + (sims > own).sum(1)
    elif mode == "pessimistic":
        rank = (sims >= own).sum(1)
    else:
        raise ValueError(mode)
    return (rank <= k).float().mean().item()


def mine_filtered(model: SentenceEncoder, a_ids, b_ids, margin: float = 0.05, top: int = 5, seed: int = 0):
    """Exercise 4. Hard negative per anchor, skipping candidates within `margin` of the positive's similarity."""
    ea, eb = embed(model, a_ids), embed(model, b_ids)
    sims = ea @ eb.T
    pos = sims.diag().clone()
    sims.fill_diagonal_(-2.0)
    sims[sims >= (pos - margin).unsqueeze(1)] = -2.0          # too close to the positive: possible false negative
    vals, idx = sims.topk(top, dim=1)
    g = torch.Generator().manual_seed(seed)
    out = torch.full((len(a_ids),), -1, dtype=torch.long)
    for i in range(len(a_ids)):
        ok = (vals[i] > -2.0).nonzero().flatten()
        if len(ok):
            out[i] = idx[i, ok[torch.randint(0, len(ok), (1,), generator=g)]]
    return out


def train_triplet(model: SentenceEncoder, a_ids, b_ids, steps: int, batch: int = 64, margin: float = 0.5,
                  lr: float = 2e-3, seed: int = 0) -> list[float]:
    """Exercise 5. Triplet loss with one random in-batch negative per anchor (a shifted positive)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    losses = []
    for _ in range(steps):
        model.train()
        idx = torch.randperm(len(a_ids), generator=g)[:batch]
        a, p = model(a_ids[idx]), model(b_ids[idx])
        n = p.roll(1, dims=0)                                  # the positive of another anchor
        loss = triplet_loss(a, p, n, margin)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def compare_losses(encoder_factory, train_a, train_b, test_a, test_b, steps: int = 200) -> dict[str, float]:
    """recall@1 of the same encoder trained with the ranking loss and with the triplet loss."""
    from contrastive_embed import train_contrastive
    torch.manual_seed(0)
    m1 = SentenceEncoder(encoder_factory())
    train_contrastive(m1, train_a, train_b, steps, batch=64)
    torch.manual_seed(0)
    m2 = SentenceEncoder(encoder_factory())
    train_triplet(m2, train_a, train_b, steps)
    f = lambda m: recall_at_k(embed(m, test_a), embed(m, test_b), (1,))[1]  # noqa: E731
    return {"ranking": f(m1), "triplet": f(m2)}

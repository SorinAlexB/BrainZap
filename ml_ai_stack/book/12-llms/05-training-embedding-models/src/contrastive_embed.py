"""Contrastive training of a sentence-embedding model, chapter 12.5.

Reuses the tiny encoder and the synthetic language of chapter 12.3.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

# Chapter 12.3 owns the encoder and the toy language; put its src/ on the import path.
_BERT_SRC = Path(__file__).resolve().parents[2] / "03-encoder-models-bert" / "src"
if str(_BERT_SRC) not in sys.path:
    sys.path.append(str(_BERT_SRC))

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from bert_mini import BertConfig, Encoder, MaskedLM, mean_pool, train_mlm  # noqa: E402,F401
from toy_topics import (SYNONYM, SIDE, TOPIC_NAMES, WORD_TOPIC, WordVocab, paraphrase,  # noqa: E402,F401
                        sentence)


class SentenceEncoder(nn.Module):
    """Encoder, mean pooling over non-padding tokens, then L2 normalisation.

    Every output has length 1, so a dot product of two outputs is their cosine similarity.
    """

    def __init__(self, encoder: Encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.encoder(ids)
        return F.normalize(mean_pool(h, ids, self.encoder.pad_id), dim=-1)


def canonical(words: list[str]) -> tuple[str, ...]:
    """A sentence with every word replaced by its side-a synonym: equal for a sentence and its paraphrase."""
    return tuple(w if SIDE.get(w, "a") == "a" else SYNONYM[w] for w in words)


def make_pairs(n: int, seed: int = 0, exclude: set | None = None):
    """n distinct (anchor, positive, topic id) triples. The positive is the paraphrase of the anchor:
    every content word replaced by its synonym, so the two share no content word.

    Sentences that contain both members of a synonym pair are skipped, so the shared-word claim holds exactly.
    Distinctness is by canonical form, so no two anchors are paraphrases of each other and
    no other positive is a correct match for an anchor. `exclude` holds canonical forms to avoid
    (use it to keep a test set disjoint from the training set).
    """
    rng = random.Random(seed)
    seen = set(exclude or ())
    out = []
    while len(out) < n:
        t = rng.randrange(len(TOPIC_NAMES))
        s = sentence(rng, TOPIC_NAMES[t])
        c = canonical(s)
        if c in seen or any(w in SYNONYM and SYNONYM[w] in s for w in s):
            continue          # also skip sentences holding both members of a synonym pair
        seen.add(c)
        out.append((s, paraphrase(s), t))
    return out


def encode_all(pairs, vocab: WordVocab, max_len: int = 12):
    """Token-id tensors for anchors and positives, plus topic labels."""
    a = torch.tensor([vocab.encode(p[0], max_len) for p in pairs])
    b = torch.tensor([vocab.encode(p[1], max_len) for p in pairs])
    return a, b, torch.tensor([p[2] for p in pairs])


# ---------------------------------------------------------------- losses

def info_nce(anchors: torch.Tensor, candidates: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """Multiple-negatives ranking loss (InfoNCE with in-batch negatives).

    anchors:    (B, d) unit vectors.
    candidates: (C, d) unit vectors with C >= B. Candidate i is the positive of anchor i; every
                other candidate (the other positives, plus any extra hard negatives in rows B..C-1)
                is a negative for that anchor.
    loss = mean_i  -log  exp(s_ii / T) / sum_j exp(s_ij / T),     s_ij = cosine(anchor_i, candidate_j)
    """
    scores = anchors @ candidates.T / temperature            # (B, C)
    labels = torch.arange(len(anchors))
    return F.cross_entropy(scores, labels)


def info_nce_symmetric(a: torch.Tensor, b: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """Average of the loss in both directions (anchor to positive and positive to anchor), as in CLIP."""
    return 0.5 * (info_nce(a, b, temperature) + info_nce(b, a, temperature))


def info_nce_reference(anchors, candidates, temperature: float = 0.05) -> float:
    """Slow reference: explicit loops, float64 arithmetic, a hand-written log-sum-exp."""
    total = 0.0
    for i, a in enumerate(anchors.double().tolist()):
        logits = [sum(x * y for x, y in zip(a, c)) / temperature for c in candidates.double().tolist()]
        m = max(logits)
        lse = m + math.log(sum(math.exp(z - m) for z in logits))
        total += lse - logits[i]
    return total / len(anchors)


def pairwise_contrastive_loss(u: torch.Tensor, v: torch.Tensor, same: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """Hadsell, Chopra and LeCun (2006): pull matching pairs together, push other pairs beyond `margin`.

    same[i] = 1 for a matching pair, 0 for a non-matching pair. loss = mean( same*d^2 + (1-same)*max(0, margin-d)^2 ).
    """
    d = (u - v).norm(dim=-1)
    return (same * d ** 2 + (1 - same) * F.relu(margin - d) ** 2).mean()


def triplet_loss(anchor: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """mean( max(0, ||a - p|| - ||a - n|| + margin) ); same as torch.nn.TripletMarginLoss up to its eps."""
    return F.relu((anchor - pos).norm(dim=-1) - (anchor - neg).norm(dim=-1) + margin).mean()


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def embed(model: SentenceEncoder, ids: torch.Tensor, batch: int = 256) -> torch.Tensor:
    model.eval()
    return torch.cat([model(ids[i:i + batch]) for i in range(0, len(ids), batch)])


def recall_at_k(queries: torch.Tensor, docs: torch.Tensor, ks=(1, 5, 10)) -> dict[int, float]:
    """Fraction of queries whose own document (same row index) is among the k most similar documents.
    Ties are broken pessimistically: the rank counts every document scoring at least as high."""
    sims = queries @ docs.T
    own = sims.diag().unsqueeze(1)
    rank = (sims >= own).sum(1)             # 1 = best
    return {k: (rank <= k).float().mean().item() for k in ks}


def mean_reciprocal_rank(queries: torch.Tensor, docs: torch.Tensor) -> float:
    sims = queries @ docs.T
    rank = (sims >= sims.diag().unsqueeze(1)).sum(1).float()
    return (1.0 / rank).mean().item()


def token_overlap_embed(ids: torch.Tensor, vocab_size: int, pad_id: int = 0) -> torch.Tensor:
    """Bag-of-words baseline: a normalised count vector over token ids (special tokens dropped)."""
    x = torch.zeros(len(ids), vocab_size)
    x.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.float))
    x[:, :5] = 0
    return F.normalize(x, dim=-1)


# ---------------------------------------------------------------- training

@torch.no_grad()
def mine_hard_negatives(model: SentenceEncoder, a_ids: torch.Tensor, b_ids: torch.Tensor, top: int = 5,
                        seed: int = 0) -> torch.Tensor:
    """For each anchor, the index of one hard negative: a random pick among the `top` most similar
    positives other than its own."""
    ea, eb = embed(model, a_ids), embed(model, b_ids)
    sims = ea @ eb.T
    sims.fill_diagonal_(-2.0)
    cand = sims.topk(top, dim=1).indices                    # (N, top)
    g = torch.Generator().manual_seed(seed)
    pick = torch.randint(0, top, (len(a_ids),), generator=g)
    return cand[torch.arange(len(a_ids)), pick]


def train_contrastive(model: SentenceEncoder, a_ids: torch.Tensor, b_ids: torch.Tensor, steps: int,
                      batch: int = 64, temperature: float = 0.05, lr: float = 2e-3, hard: bool = False,
                      refresh: int = 50, seed: int = 0) -> list[float]:
    """Train with the multiple-negatives ranking loss. With hard=True, every `refresh` steps the model
    mines, for every anchor, a hard negative among the other positives, and each batch also contains
    the hard negative of every anchor as extra candidates. Returns per-step losses."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    losses, hard_idx = [], None
    for step in range(steps):
        if hard and step % refresh == 0:
            hard_idx = mine_hard_negatives(model, a_ids, b_ids, seed=seed + step)
        model.train()
        idx = torch.randperm(len(a_ids), generator=g)[:batch]
        ea = model(a_ids[idx])
        cand = model(b_ids[idx])
        if hard:
            cand = torch.cat([cand, model(b_ids[hard_idx[idx]])])
        loss = info_nce(ea, cand, temperature)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses

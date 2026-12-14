"""Embedding models with little or no labelled data (chapter 12.22): Augmented SBERT, TSDAE, SimCSE, domain adaptation.

Everything runs on the toy language of chapter 12.3 and reuses the encoder of that chapter and the sentence
encoder, the ranking loss and the STS tools of chapter 12.5.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

_BOOK = Path(__file__).resolve().parents[2]
for _p in (_BOOK / "05-training-embedding-models" / "src", _BOOK / "03-encoder-models-bert" / "src"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from bert_mini import BertConfig, Encoder, MaskedLM, mean_pool, train_mlm  # noqa: E402,F401
from contrastive_embed import SentenceEncoder, info_nce, info_nce_symmetric  # noqa: E402,F401
from sbert_objectives import cosine_similarity_loss, encode_words, sts_scores  # noqa: E402,F401
from toy_topics import WordVocab  # noqa: E402,F401


# --------------------------------------------------------------------------- Augmented SBERT

def pair_ids(a: list[list[str]], b: list[list[str]], vocab: WordVocab, max_len: int = 24) -> torch.Tensor:
    """[CLS] a [SEP] b [SEP] for each pair, padded to max_len (the cross-encoder input)."""
    rows = []
    for x, y in zip(a, b):
        ids = [vocab.cls] + [vocab.stoi[w] for w in x] + [vocab.sep] + [vocab.stoi[w] for w in y] + [vocab.sep]
        rows.append(ids + [vocab.pad] * (max_len - len(ids)))
    return torch.tensor(rows)


class CrossEncoder(nn.Module):
    """An encoder reads both sentences together; a linear layer on the [CLS] vector gives one similarity logit."""

    def __init__(self, encoder: Encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.cfg.d_model, 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(ids)[:, 0]).squeeze(-1)

    @torch.no_grad()
    def score(self, ids: torch.Tensor) -> torch.Tensor:
        """Similarity in [0, 1]."""
        self.eval()
        return torch.sigmoid(self(ids))


def train_cross_encoder(ce: CrossEncoder, ids: torch.Tensor, labels: torch.Tensor, steps: int, batch: int = 32,
                        lr: float = 5e-4, seed: int = 0) -> list[float]:
    """Binary cross-entropy with soft labels in [0, 1]."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(ce.parameters(), lr=lr, weight_decay=0.01)
    losses = []
    for _ in range(steps):
        ce.train()
        i = torch.randint(0, len(ids), (min(batch, len(ids)),), generator=g)
        loss = F.binary_cross_entropy_with_logits(ce(ids[i]), labels[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def random_pairs(n_sents: int, n_pairs: int, seed: int = 0) -> list[tuple[int, int]]:
    """Random recombination: index pairs (i, j), i != j, drawn uniformly. Most are unrelated."""
    rng = random.Random(seed)
    out = []
    while len(out) < n_pairs:
        i, j = rng.randrange(n_sents), rng.randrange(n_sents)
        if i != j:
            out.append((i, j))
    return out


@torch.no_grad()
def neighbour_pairs(emb: torch.Tensor, k: int) -> list[tuple[int, int]]:
    """Semantic-search sampling: pair every sentence with its k nearest neighbours (cosine) among the others."""
    emb = F.normalize(emb, dim=-1)
    sims = emb @ emb.T
    sims.fill_diagonal_(-2.0)
    top = sims.topk(k, dim=1).indices
    return [(i, int(j)) for i in range(len(emb)) for j in top[i]]


def train_bi_encoder_cosine(model: SentenceEncoder, a_ids: torch.Tensor, b_ids: torch.Tensor, labels: torch.Tensor,
                            steps: int, batch: int = 32, lr: float = 5e-4, seed: int = 0) -> list[float]:
    """CosineSimilarityLoss: regress cos(u, v) onto a graded label (gold or silver)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    losses = []
    for _ in range(steps):
        model.train()
        i = torch.randint(0, len(a_ids), (min(batch, len(a_ids)),), generator=g)
        loss = cosine_similarity_loss(model(a_ids[i]), model(b_ids[i]), labels[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


# --------------------------------------------------------------------------- TSDAE

def delete_tokens(ids: torch.Tensor, ratio: float, generator: torch.Generator, special_ids: tuple[int, ...] = (0, 1, 2),
                  pad_id: int = 0) -> torch.Tensor:
    """Delete about `ratio` of the ordinary tokens of every row, keep at least one, and close the gaps.

    Special tokens ([PAD], [CLS], [SEP]) are never deleted. The result has the same shape, padded on the right.
    """
    out = torch.full_like(ids, pad_id)
    special = torch.zeros_like(ids, dtype=torch.bool)
    for s in special_ids:
        special |= ids == s
    u = torch.rand(ids.shape, generator=generator)
    for r in range(len(ids)):
        ordinary = (~special[r]).nonzero().flatten()
        if len(ordinary) == 0:
            out[r] = ids[r]
            continue
        drop = ordinary[u[r, ordinary] < ratio]
        if len(drop) == len(ordinary):                       # keep at least one ordinary token
            drop = drop[drop != ordinary[u[r, ordinary].argmax()]]
        keep = torch.ones(ids.shape[1], dtype=torch.bool)
        keep[drop] = False
        keep &= ids[r] != pad_id
        kept = ids[r][keep]
        out[r, :len(kept)] = kept
    return out


class TSDAE(nn.Module):
    """Transformer-based sequential denoising auto-encoder.

    The encoder reads a corrupted sentence and pools it into ONE vector (CLS or mean). A small decoder, whose
    cross-attention sees only that vector as its memory, must rewrite the original sentence. The decoder output
    layer is tied to the encoder's token embeddings.
    """

    def __init__(self, encoder: Encoder, pooling: str = "cls", n_heads: int = 4):
        super().__init__()
        assert pooling in {"cls", "mean"}
        d = encoder.cfg.d_model
        self.encoder, self.pooling = encoder, pooling
        self.pos = nn.Embedding(encoder.cfg.max_len, d)
        layer = nn.TransformerDecoderLayer(d, n_heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=1)
        self.ln = nn.LayerNorm(d)

    def sentence_vector(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.encoder(ids)
        return h[:, 0] if self.pooling == "cls" else mean_pool(h, ids, self.encoder.pad_id)

    def forward(self, corrupted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        memory = self.sentence_vector(corrupted).unsqueeze(1)                       # (B, 1, d)
        T = target.shape[1]
        x_in = torch.cat([torch.full_like(target[:, :1], 1), target[:, :-1]], dim=1)   # shift right, start with [CLS]
        y = self.encoder.tok(x_in) + self.pos(torch.arange(T))
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        h = self.ln(self.decoder(y, memory, tgt_mask=causal))
        return h @ self.encoder.tok.weight.T                                         # tied output layer

    def loss(self, corrupted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = self(corrupted, target)
        return F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=self.encoder.pad_id)


def train_tsdae(model: TSDAE, data: torch.Tensor, steps: int, ratio: float = 0.6, batch: int = 64, lr: float = 1e-3,
                seed: int = 0) -> list[float]:
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    losses = []
    for _ in range(steps):
        model.train()
        ids = data[torch.randint(0, len(data), (batch,), generator=g)]
        loss = model.loss(delete_tokens(ids, ratio, g), ids)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


# --------------------------------------------------------------------------- SimCSE

def train_simcse(model: SentenceEncoder, data: torch.Tensor, steps: int, batch: int = 64, temperature: float = 0.05,
                 lr: float = 5e-4, seed: int = 0) -> list[float]:
    """Unsupervised SimCSE: encode each sentence twice with dropout active; the two views are the positive pair,
    the other sentences of the batch are the negatives. The model needs a dropout rate above zero."""
    assert model.encoder.cfg.dropout > 0, "SimCSE needs dropout > 0"
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    losses = []
    for _ in range(steps):
        model.train()
        ids = data[torch.randint(0, len(data), (batch,), generator=g)]
        loss = info_nce_symmetric(model(ids), model(ids), temperature)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses

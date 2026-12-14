"""SBERT training objectives, a toy NLI set and STS evaluation (chapter 12.5, Steps 7 to 10).

A toy natural-language-inference set in the language of 12.3: for a premise, the entailed sentence is its
paraphrase, the contradicted one swaps the roles of its first and last nouns, and the neutral one is a
different sentence about the same topic.
"""
from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from contrastive_embed import (SYNONYM, SIDE, TOPIC_NAMES, WORD_TOPIC, SentenceEncoder, WordVocab, canonical, info_nce,
                               paraphrase, sentence)
from toy_topics import TOPICS

NOUNS = {w for t in TOPICS.values() for pair in t["noun"] for w in pair}


def cross_encoder_passes(n: int) -> int:
    """Forward passes a cross-encoder needs to compare every pair of n sentences: n (n - 1) / 2."""
    return n * (n - 1) // 2


def role_swap(words: list[str]) -> list[str] | None:
    """Swap the first and the last noun (subject and object). None if the sentence has fewer than two different nouns."""
    idx = [i for i, w in enumerate(words) if w in NOUNS]
    if len(idx) < 2 or canonical([words[idx[0]]]) == canonical([words[idx[-1]]]):
        return None
    out = list(words)
    out[idx[0]], out[idx[-1]] = words[idx[-1]], words[idx[0]]
    return out


def concepts(words: list[str]) -> frozenset[str]:
    """The set of content concepts of a sentence: each content word replaced by its side-a synonym."""
    return frozenset(w if SIDE[w] == "a" else SYNONYM[w] for w in words if w in SIDE)


def concept_jaccard(a: list[str], b: list[str]) -> float:
    """Graded gold similarity: |shared concepts| / |all concepts|. Equal to 1 for a sentence and its paraphrase."""
    ca, cb = concepts(a), concepts(b)
    return len(ca & cb) / len(ca | cb)


def make_nli(n: int, seed: int = 0, topic_sentences: int = 4000):
    """n premises with (entailment, contradiction, neutral) sentences. Returns a list of dicts of word lists."""
    rng = random.Random(seed)
    pool: dict[int, list[list[str]]] = {t: [] for t in range(len(TOPIC_NAMES))}
    for _ in range(topic_sentences):
        t = rng.randrange(len(TOPIC_NAMES))
        pool[t].append(sentence(rng, TOPIC_NAMES[t]))
    out, seen = [], set()
    while len(out) < n:
        t = rng.randrange(len(TOPIC_NAMES))
        s = sentence(rng, TOPIC_NAMES[t])
        c = role_swap(s)
        if c is None or canonical(s) in seen or any(w in SYNONYM and SYNONYM[w] in s for w in s):
            continue
        neutral = rng.choice([x for x in pool[t] if canonical(x) != canonical(s) and canonical(x) != canonical(c)])
        seen.add(canonical(s))
        out.append({"premise": s, "entail": paraphrase(s), "contra": c, "neutral": neutral, "topic": t})
    return out


def encode_words(sents: list[list[str]], vocab: WordVocab, max_len: int = 12) -> torch.Tensor:
    return torch.tensor([vocab.encode(s, max_len) for s in sents])


def make_sts(n: int, seed: int = 1):
    """n sentence pairs with graded gold similarity (concept Jaccard): paraphrases, partly edited paraphrases,
    random same-topic sentences and other-topic sentences. Returns (a words, b words, gold)."""
    rng = random.Random(seed)
    content = {t: [w for w in WORD_TOPIC if WORD_TOPIC[w] == TOPIC_NAMES[t]] for t in range(len(TOPIC_NAMES))}
    A, B, gold = [], [], []
    while len(A) < n:
        t = rng.randrange(len(TOPIC_NAMES))
        a = sentence(rng, TOPIC_NAMES[t])
        kind = rng.randrange(4)
        if kind == 0:
            b = paraphrase(a)
        elif kind == 1:                                  # edit 1 to 3 content words, then paraphrase
            b = list(a)
            slots = [i for i, w in enumerate(b) if w in SIDE]
            for i in rng.sample(slots, rng.randint(1, min(3, len(slots)))):
                b[i] = rng.choice([w for w in content[t] if w in NOUNS] if b[i] in NOUNS else [w for w in content[t] if w not in NOUNS])
            b = paraphrase(b)
        elif kind == 2:
            b = sentence(rng, TOPIC_NAMES[t])
        else:
            b = sentence(rng, TOPIC_NAMES[(t + 1 + rng.randrange(3)) % 4])
        if any(w in SYNONYM and SYNONYM[w] in a for w in a) or any(w in SYNONYM and SYNONYM[w] in b for w in b):
            continue
        A.append(a); B.append(b); gold.append(concept_jaccard(a, b))
    return A, B, np.array(gold)


# --------------------------------------------------------------------------- correlations

def rank_data(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        ranks[m] = ranks[m].mean()
    return ranks


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rank correlation: the Pearson correlation of the average ranks."""
    return pearson(rank_data(np.asarray(x, float)), rank_data(np.asarray(y, float)))


def sts_scores(embed_fn, A: torch.Tensor, B: torch.Tensor, gold: np.ndarray) -> dict[str, float]:
    """Spearman and Pearson correlation between the cosine of the two embeddings and the gold similarity."""
    with torch.no_grad():
        ea, eb = embed_fn(A), embed_fn(B)
        cos = F.cosine_similarity(ea, eb, dim=-1).numpy()
    return {"spearman": spearman(cos, gold), "pearson": pearson(cos, gold)}


# --------------------------------------------------------------------------- objectives

class SoftmaxHead(nn.Module):
    """SBERT's classification objective: a linear layer on [u; v; |u - v|], three classes."""

    def __init__(self, d: int, n_classes: int = 3):
        super().__init__()
        self.linear = nn.Linear(3 * d, n_classes)

    def features(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.cat([u, v, (u - v).abs()], dim=-1)

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.linear(self.features(u, v))


def cosine_similarity_loss(u: torch.Tensor, v: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Mean squared error between cos(u, v) and the target similarity."""
    return F.mse_loss(F.cosine_similarity(u, v, dim=-1), label)


def margin_mse_loss(student_pos: torch.Tensor, student_neg: torch.Tensor, teacher_margin: torch.Tensor) -> torch.Tensor:
    """MarginMSE: match the student's score gap (positive minus negative) to the gap of a teacher such as a cross-encoder."""
    return F.mse_loss(student_pos - student_neg, teacher_margin)


def train_nli_objective(model: SentenceEncoder, nli_ids: dict[str, torch.Tensor], objective: str, steps: int,
                        batch: int = 48, lr: float = 1e-3, temperature: float = 0.05, seed: int = 0) -> list[float]:
    """Train `model` on the toy NLI data with one objective: 'softmax' (3 classes), 'cosine' (MSE to 1/0/0)
    or 'mnr' (multiple-negatives ranking on (premise, entailment, contradiction as hard negative))."""
    g = torch.Generator().manual_seed(seed)
    n = len(nli_ids["premise"])
    head = SoftmaxHead(model.encoder.cfg.d_model) if objective == "softmax" else None
    params = list(model.parameters()) + (list(head.parameters()) if head else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    losses = []
    for _ in range(steps):
        model.train()
        i = torch.randperm(n, generator=g)[:batch]
        if objective == "mnr":
            loss = info_nce(model(nli_ids["premise"][i]), torch.cat([model(nli_ids["entail"][i]), model(nli_ids["contra"][i])]), temperature)
        else:
            kinds = torch.randint(0, 3, (len(i),), generator=g)            # 0 entail, 1 contra, 2 neutral
            second = torch.stack([nli_ids["entail"][i], nli_ids["contra"][i], nli_ids["neutral"][i]])[kinds, torch.arange(len(i))]
            u, v = model(nli_ids["premise"][i]), model(second)
            if objective == "softmax":
                loss = F.cross_entropy(head(u, v), kinds)
            elif objective == "cosine":
                loss = cosine_similarity_loss(u, v, (kinds == 0).float())
            else:
                raise ValueError(objective)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


# --------------------------------------------------------------------------- static word vectors

def static_sentence_embedder(sentences: list[list[str]], vocab: WordVocab, dim: int = 16, window: int = 3):
    """Averaged static word vectors from PPMI + SVD of word co-occurrence counts (the count-based route of 10.5).
    Returns a function from a token-id tensor to unit-length sentence vectors (padding and special tokens ignored)."""
    V = len(vocab)
    C = np.zeros((V, V))
    for s in sentences:
        ids = [vocab.stoi[w] for w in s]
        for i, a in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    C[a, ids[j]] += 1
    total, row = C.sum(), C.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(C * total / (row @ row.T))
    ppmi = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
    u, s, _ = np.linalg.svd(ppmi)
    W = torch.tensor(u[:, :dim] * np.sqrt(s[:dim]), dtype=torch.float32)

    def embed_fn(ids: torch.Tensor) -> torch.Tensor:
        keep = (ids >= 5).unsqueeze(-1).float()                     # drop PAD, CLS, SEP, MASK, UNK
        return F.normalize((W[ids] * keep).sum(1) / keep.sum(1).clamp(min=1), dim=-1)
    return embed_fn

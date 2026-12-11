"""BLEU, ROUGE and BERTScore from scratch (chapter 12.19, Step 7).

BLEU and ROUGE compare the words of a candidate with the words of a reference; BERTScore compares contextual token
embeddings, here those of the masked-language-model encoder of chapter 12.3.
"""
from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

_BERT_SRC = Path(__file__).resolve().parents[2] / "03-encoder-models-bert" / "src"
if str(_BERT_SRC) not in sys.path:
    sys.path.append(str(_BERT_SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bert_mini import BertConfig, Encoder, MaskedLM, train_mlm  # noqa: E402,F401
from toy_topics import TOPICS, WordVocab, corpus  # noqa: E402,F401

NOUNS = {w for t in TOPICS.values() for pair in t['noun'] for w in pair}


def ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def clipped_precision(candidate: Sequence[str], references: Sequence[Sequence[str]], n: int) -> tuple[int, int]:
    """(clipped matches, candidate n-gram count): each candidate n-gram counts at most as often as it occurs in the
    reference that contains it most often."""
    cand = ngrams(candidate, n)
    best: Counter = Counter()
    for ref in references:
        for g, c in ngrams(ref, n).items():
            best[g] = max(best[g], c)
    return sum(min(c, best[g]) for g, c in cand.items()), sum(cand.values())


def brevity_penalty(cand_len: int, ref_len: int) -> float:
    """1 if the candidate is at least as long as the reference, else exp(1 - ref_len / cand_len)."""
    if cand_len == 0:
        return 0.0
    return 1.0 if cand_len >= ref_len else math.exp(1 - ref_len / cand_len)


def bleu(candidate: Sequence[str], references: Sequence[Sequence[str]], max_n: int = 4, smooth: bool = False) -> float:
    """Sentence BLEU: brevity penalty times the geometric mean of the clipped n-gram precisions for n = 1..max_n.
    With smooth=True a zero count of matches for n > 1 is replaced by 1 and the total by total + 1 (add-one smoothing);
    without it, one empty order makes the score 0."""
    logs = []
    for n in range(1, max_n + 1):
        match, total = clipped_precision(candidate, references, n)
        if total == 0:
            return 0.0
        if match == 0:
            if not smooth or n == 1:
                return 0.0
            match, total = 1, total + 1
        logs.append(math.log(match / total))
    ref_len = min((abs(len(r) - len(candidate)), len(r)) for r in references)[1]          # closest reference length
    return brevity_penalty(len(candidate), ref_len) * math.exp(sum(logs) / max_n)


def rouge_n(candidate: Sequence[str], reference: Sequence[str], n: int) -> dict[str, float]:
    """ROUGE-N: n-gram overlap against one reference. Recall = matches / reference n-grams, precision = matches /
    candidate n-grams, F = their harmonic mean."""
    c, r = ngrams(candidate, n), ngrams(reference, n)
    match = sum(min(v, r[g]) for g, v in c.items())
    p = match / sum(c.values()) if c else 0.0
    rec = match / sum(r.values()) if r else 0.0
    return {"precision": p, "recall": rec, "f": 2 * p * rec / (p + rec) if p + rec else 0.0}


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence (words in the same order, not necessarily adjacent)."""
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l(candidate: Sequence[str], reference: Sequence[str]) -> dict[str, float]:
    l = lcs_length(candidate, reference)
    p = l / len(candidate) if candidate else 0.0
    rec = l / len(reference) if reference else 0.0
    return {"precision": p, "recall": rec, "f": 2 * p * rec / (p + rec) if p + rec else 0.0}


def pretrain_encoder(vocab: WordVocab, steps: int = 800, seed: int = 0) -> Encoder:
    """The 12.3 recipe: a 2-layer encoder pretrained with masked-language modelling on 4,000 toy sentences."""
    cfg = BertConfig(vocab_size=len(vocab), max_len=12, d_model=64, n_heads=4, n_layers=2)
    sents, _ = corpus(4000, seed=0)
    ids = torch.tensor([vocab.encode(s, 12) for s in sents])
    torch.manual_seed(seed)
    mlm = MaskedLM(cfg)
    train_mlm(mlm, ids, vocab.mask, [0, 1, 2, 3, 4], steps=steps, batch=64, lr=2e-3)
    return mlm.encoder


@torch.no_grad()
def token_embeddings(encoder: Encoder, vocab: WordVocab, words: Sequence[str]) -> torch.Tensor:
    """Unit-length contextual vector of every word of a sentence (the [CLS] and [SEP] positions are dropped)."""
    encoder.eval()
    ids = torch.tensor([vocab.encode(list(words), 12)])
    h = encoder(ids)[0, 1:1 + len(words)]
    return torch.nn.functional.normalize(h, dim=-1)


def bertscore(candidate: Sequence[str], reference: Sequence[str], encoder: Encoder, vocab: WordVocab) -> dict[str, float]:
    """Greedy matching of contextual embeddings. Precision: every candidate token takes the cosine of its most similar
    reference token, averaged. Recall: the same from the reference side. F1 is their harmonic mean."""
    c, r = token_embeddings(encoder, vocab, candidate), token_embeddings(encoder, vocab, reference)
    sim = c @ r.T
    p, rec = sim.max(1).values.mean().item(), sim.max(0).values.mean().item()
    return {"precision": p, "recall": rec, "f1": 2 * p * rec / (p + rec) if p + rec else 0.0}


def swap_first_last_noun(words: Sequence[str]) -> list[str] | None:
    """The same words with the first and the last noun exchanged (subject and object): the wrong meaning with almost
    complete word overlap. None if the sentence has fewer than two different nouns."""
    idx = [i for i, w in enumerate(words) if w in NOUNS]
    if len(idx) < 2 or words[idx[0]] == words[idx[-1]]:
        return None
    out = list(words)
    out[idx[0]], out[idx[-1]] = out[idx[-1]], out[idx[0]]
    return out

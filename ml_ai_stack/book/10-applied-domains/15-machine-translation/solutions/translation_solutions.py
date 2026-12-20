"""Solutions to the exercises of chapter 10.15."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from translation import align_model1, corpus_bleu, ngrams  # noqa: E402


def brevity_penalty(c: int, r: int) -> float:
    """exp(1 - r / c) when the hypothesis length c is shorter than the reference length r, else 1. Without
    it, a system could output only the words it is sure of and get perfect precision."""
    if c == 0:
        return 0.0
    return 1.0 if c > r else math.exp(1 - r / c)


def sentence_bleu_smoothed(h: list[str], r: list[str], max_n: int = 4) -> float:
    """Sentence BLEU with add-one smoothing on the n-gram precisions for n > 1 (Lin and Och 2004), so one
    missing 4-gram no longer zeroes the score. Useful for per-sentence analysis, not for reporting."""
    logs = []
    for n in range(1, max_n + 1):
        hn, rn = ngrams(h, n), ngrams(r, n)
        m = sum(min(v, rn[g]) for g, v in hn.items())
        t = max(len(h) - n + 1, 0)
        if n == 1:
            if m == 0:
                return 0.0
            logs.append(math.log(m / t))
        else:
            logs.append(math.log((m + 1) / (t + 1)))
    return 100 * brevity_penalty(len(h), len(r)) * math.exp(sum(logs) / max_n)


def paired_bootstrap(h1, h2, refs, n: int = 1000, seed: int = 0) -> float:
    """Koehn 2004: resample test sentences with replacement n times and return the fraction of samples in
    which system 1 has higher corpus BLEU than system 2. Above 0.95: the difference is unlikely to be
    luck of the test set."""
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(n):
        idx = rng.integers(0, len(refs), len(refs))
        b1 = corpus_bleu([h1[i] for i in idx], [refs[i] for i in idx])
        b2 = corpus_bleu([h2[i] for i in idx], [refs[i] for i in idx])
        wins += b1 > b2
    return wins / n


def tag_synthetic(pairs, tag: str = "<bt>"):
    """Tagged back-translation (Caswell et al. 2019): prefix each synthetic source with a tag so the model
    can tell noisy synthetic input from real input. At test time no tag is used."""
    return [([tag] + list(s), t) for s, t in pairs]


def symmetric_alignment(t_ef, t_fe, e_sent, f_sent) -> set[tuple[int, int]]:
    """Align in both directions with Model 1 and keep only links found by both (the intersection), as
    (source index, target index) pairs. Intersection raises precision at the cost of recall; grow-diag
    heuristics then add neighbouring links back."""
    fe = {(i, j) for j, i in enumerate(align_model1(t_ef, e_sent, f_sent)) if i >= 0}
    ef = {(i, j) for i, j in enumerate(align_model1(t_fe, f_sent, e_sent)) if j >= 0}
    return fe & {(i, j) for i, j in ef}

"""Solutions to the exercises of chapter 10.17."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from summarization import evaluate, mmr, rouge_all, tfidf_matrix, tokens  # noqa: E402


def luhn(sents: list[str], k: int, top_words: int = 10) -> list[int]:
    """Luhn 1958: find the most frequent content words (ignoring very short words) and score each sentence
    by how many of them it contains, normalised by sentence length."""
    toks = [[t for t in tokens(s) if len(t) > 3] for s in sents]
    freq: dict[str, int] = {}
    for ts in toks:
        for t in ts:
            freq[t] = freq.get(t, 0) + 1
    sig = set(sorted(freq, key=lambda t: (-freq[t], t))[:top_words])
    scores = [sum(t in sig for t in ts) / max(len(ts), 1) for ts in toks]
    return list(np.argsort(-np.array(scores), kind="stable")[:k])


def best_lambda(articles, grid=(0.3, 0.5, 0.7, 0.8, 0.9, 1.0), k: int = 2) -> float:
    """Pick MMR's lambda by mean ROUGE-1 + ROUGE-2 on validation articles."""
    def score(lam):
        r = evaluate(lambda s, kk: mmr(s, kk, lam=lam), articles, k)
        return r[0] + r[1]
    return max(grid, key=score)


def query_focused(sents: list[str], query: str, k: int, lam: float = 0.7) -> list[int]:
    """Query-focused summarisation: relevance is similarity to the query instead of to the document."""
    M = tfidf_matrix(sents + [query])
    rel = M[:-1] @ M[-1]
    return mmr(sents, k, lam=lam, relevance=rel)


def compression_ratio(summary: str, source: str) -> float:
    """Summary length over source length in tokens."""
    return len(tokens(summary)) / max(len(tokens(source)), 1)


def novel_ngram_rate(summary: str, source: str, n: int = 2) -> float:
    """Fraction of the summary's n-grams that do not occur in the source: 0 for extractive summaries; a
    measure of how abstractive a summary is (and a warning sign when unexpectedly high)."""
    s, src = tokens(summary), tokens(source)
    sg = [tuple(s[i:i + n]) for i in range(len(s) - n + 1)]
    srcg = {tuple(src[i:i + n]) for i in range(len(src) - n + 1)}
    return sum(g not in srcg for g in sg) / max(len(sg), 1)

"""Solutions to the exercises of chapter 10.16."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from question_answering import STOP, tokenize  # noqa: E402


def max_over_references(pred: str, golds: list[str], metric) -> float:
    """SQuAD scores a prediction against every reference answer and keeps the best."""
    return max(metric(pred, g) for g in golds)


def recall_at_k(bm25, questions: list[str], gold_idx: list[int], k: int) -> float:
    """Fraction of questions whose gold passage is in BM25's top k (stop words removed from the query)."""
    hits = [g in bm25.top([t for t in tokenize(q) if t not in STOP], k) for q, g in zip(questions, gold_idx)]
    return float(np.mean(hits))


def sliding_windows(n_tokens: int, size: int, stride: int) -> list[tuple[int, int]]:
    """Overlapping windows [start, end) covering a long document, as readers with a fixed input length use.
    Consecutive windows overlap by size - stride tokens, so an answer near a boundary is whole in at least
    one window if it is shorter than the overlap."""
    if n_tokens <= size:
        return [(0, n_tokens)]
    starts = list(range(0, n_tokens - size + 1, stride))
    if starts[-1] + size < n_tokens:
        starts.append(n_tokens - size)
    return [(s, s + size) for s in starts]


def best_span_vectorized(start: np.ndarray, end: np.ndarray, off: int, n: int, max_answer_len: int = 4):
    """Same result as best_span with an outer sum and a band mask instead of two Python loops."""
    s, e = start[off:n], end[off:n]
    total = s[:, None] + e[None, :]
    i, j = np.indices(total.shape)
    total = np.where((j >= i) & (j < i + max_answer_len), total, -np.inf)
    a, b = np.unravel_index(np.argmax(total), total.shape)
    return (off + int(a), off + int(b)), float(total[a, b])


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Cormack et al. 2009: each document scores sum over rankings of 1 / (k + rank). A robust way to combine
    BM25 with a dense retriever without calibrating their scores."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for r, d in enumerate(ranking, start=1):
            score[d] = score.get(d, 0.0) + 1.0 / (k + r)
    return sorted(score, key=lambda d: (-score[d], d))

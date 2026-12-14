"""Solutions to the exercises of chapter 13.5."""
from __future__ import annotations

import math

import numpy as np

from advanced_rag import BM25, CharNgramRetriever, Chunk, load_chunks, load_queries, ndcg_at_k, relevance


def bm25_term_score(f: float, doc_len: float, avgdl: float, n_docs: int, doc_freq: int,
                    k1: float = 1.2, b: float = 0.75) -> float:
    """Exercise 1. idf * f (k1 + 1) / (f + k1 (1 - b + b |d| / avgdl)), with Lucene's idf.

    For f = 2, |d| = 30, avgdl = 40, N = 50, n(t) = 5: idf = ln(1 + 45.5/5.5) = 2.2271;
    length factor 1 - .75 + .75 * .75 = .8125; contribution = 2.2271 * 2 * 2.2 / (2 + 1.2 * .8125) = 3.2938.
    As f grows the fraction f (k1 + 1) / (f + norm) tends to k1 + 1 = 2.2, so the contribution saturates
    at idf * 2.2 = 4.90 however often the term repeats.
    """
    idf = math.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
    norm = k1 * (1 - b + b * doc_len / avgdl)
    return idf * f * (k1 + 1) / (f + norm)


def rrf_scores(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> dict[int, float]:
    """Exercise 2 and 5. (Weighted) reciprocal rank fusion scores, ranks starting at 1.

    A = [3, 1, 2, 0], B = [1, 0, 3, 2]. With k = 60: chunk 1 gets 1/62 + 1/61, chunk 3 gets 1/61 + 1/63,
    so the order is 1, 3, 0, 2 (chunk 0: 1/64 + 1/62, chunk 2: 1/63 + 1/64; 0 beats 2). With k = 1 the
    top ranks dominate: chunk 3 has 1/2 + 1/4 = .75 and chunk 1 has 1/3 + 1/2 = .833, so chunk 1 wins
    again, but the gap to the others grows. A small k makes rank 1 worth much more than rank 2, so
    a chunk that is first for one retriever and second for the other beats one that is second for both.
    """
    weights = weights or [1.0] * len(rankings)
    score: dict[int, float] = {}
    for w, ranking in zip(weights, rankings):
        for r, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0.0) + w / (k + r)
    return score


def weighted_rrf(rankings: list[list[int]], weights: list[float], k: int = 60) -> list[int]:
    """Exercise 5. Order chunks by weighted RRF score (ties by smaller id)."""
    s = rrf_scores(rankings, k, weights)
    return sorted(s, key=lambda d: (-s[d], d))


def ndcg_graded(rels: list[float], k: int, exponential: bool = False) -> float:
    """Exercise 3. nDCG@k with gain rel (linear) or 2^rel - 1 (exponential).

    For [1, 3, 0, 2]: linear 0.788, exponential 0.714 (see the tests). The exponential gain makes the one
    grade-3 item worth 7 and each grade-1 item worth 1, so putting the grade-3 item at rank 2 instead of
    rank 1 costs more, and the score is lower.
    """
    gain = (lambda r: 2.0 ** r - 1.0) if exponential else (lambda r: float(r))
    disc = lambda i: math.log2(i + 2)
    dcg = sum(gain(r) / disc(i) for i, r in enumerate(rels[:k]))
    ideal = sorted(rels, reverse=True)
    idcg = sum(gain(r) / disc(i) for i, r in enumerate(ideal[:k]))
    return dcg / idcg if idcg else 0.0


def answer_ranks(rank_fn, chunks: list[Chunk], queries: list[dict]) -> list[int]:
    """Rank (1 = best) of the first chunk containing the gold answer, for every query."""
    out = []
    for q in queries:
        rel = relevance(chunks, q)
        out.append([rel[i] for i in rank_fn(q["q"])].index(1) + 1)
    return out


def bm25_sweep(chunks: list[Chunk], queries: list[dict], k1s, bs) -> dict[tuple[float, float], dict[str, float]]:
    """Exercise 4. hit@1 and MRR of BM25 for every (k1, b)."""
    out = {}
    for k1 in k1s:
        for b in bs:
            ranks = np.array(answer_ranks(BM25(chunks, k1=k1, b=b).rank, chunks, queries))
            out[(k1, b)] = {"hit@1": float(np.mean(ranks == 1)), "mrr": float(np.mean(1 / ranks))}
    return out


def queries_changed(ranks_a: list[int], ranks_b: list[int]) -> int:
    """Exercise 4. Number of queries where the answer's rank differs between two systems."""
    return int(sum(a != b for a, b in zip(ranks_a, ranks_b)))


def cv_weighted_fusion(chunks: list[Chunk], queries: list[dict], weights=(0.5, 1.0, 2.0, 4.0), folds: int = 5) -> dict:
    """Exercise 5. Pick the char-retriever weight on the training folds, score the held-out fold, pool.

    Returns the pooled CV hit@1, the chosen weights per fold, and the hit@1 of equal-weight RRF and of the
    char retriever alone on the same queries.
    """
    bm, ch = BM25(chunks), CharNgramRetriever(chunks)
    rank_b = {q["q"]: bm.rank(q["q"]) for q in queries}
    rank_c = {q["q"]: ch.rank(q["q"]) for q in queries}

    def first(q, w):
        order = weighted_rrf([rank_b[q["q"]], rank_c[q["q"]]], [1.0, w])
        rel = relevance(chunks, q)
        return rel[order[0]]

    hits, chosen = [], []
    for f in range(folds):
        train = [q for i, q in enumerate(queries) if i % folds != f]
        test = [q for i, q in enumerate(queries) if i % folds == f]
        best = max(weights, key=lambda w: (sum(first(q, w) for q in train), -abs(math.log(w))))
        chosen.append(best)
        hits += [first(q, best) for q in test]
    equal = np.mean([first(q, 1.0) for q in queries])
    alone = np.mean([relevance(chunks, q)[rank_c[q["q"]][0]] for q in queries])
    return {"cv_hit@1": float(np.mean(hits)), "chosen": chosen, "equal_weights": float(equal), "char_alone": float(alone)}

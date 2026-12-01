"""An inverted index for chapter 13.5: postings lists, and BM25 computed by walking only the postings of the query terms."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from advanced_rag import BM25, Chunk, terms


class InvertedIndex:
    """term -> postings list of (chunk number, term frequency), plus the chunk lengths that BM25 needs. It stores the same
    numbers as the dense scorer in `BM25`, laid out so that a query touches only the chunks that contain one of its terms."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        self.chunks, self.k1, self.b = chunks, k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.length = np.zeros(len(chunks))
        for i, c in enumerate(chunks):
            tf = Counter(terms(c.text))
            self.length[i] = sum(tf.values())
            for t, f in tf.items():
                self.postings[t].append((i, f))
        self.avgdl = float(self.length.mean())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def search(self, query: str, k: int = 10) -> tuple[list[int], dict[int, float], int]:
        """Return (top-k chunk numbers, scores of every touched chunk, number of postings read)."""
        scores: dict[int, float] = defaultdict(float)
        read = 0
        for t in set(terms(query)):
            for i, f in self.postings.get(t, []):
                read += 1
                norm = self.k1 * (1 - self.b + self.b * self.length[i] / self.avgdl)
                scores[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        top = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        return top, dict(scores), read

    def size_in_postings(self) -> int:
        return sum(len(p) for p in self.postings.values())


def dense_matches_inverted(bm: BM25, index: InvertedIndex, query: str) -> bool:
    """The dense scorer and the postings walk agree on every chunk (untouched chunks have score 0 in both)."""
    dense = bm.scores(query)
    _, sparse, _ = index.search(query, k=len(index.chunks))
    full = np.zeros(len(dense))
    for i, s in sparse.items():
        full[i] = s
    return bool(np.allclose(dense, full))

"""What a vector database adds to an index: metadata filters, upserts and deletes, and domain shift (chapter 13.3)."""
from __future__ import annotations

import numpy as np

from vector_search import FILLER, IVFIndex, TfidfEmbedder, CooccurrenceEmbedder, l2_normalize  # noqa: F401


class FilteredIVF:
    """An IVF index with a metadata value per vector, a delete flag, and upserts without a rebuild."""

    def __init__(self, index: IVFIndex, metadata: np.ndarray):
        self.ivf = index
        self.vectors = [v for v in index.base]
        self.meta = list(metadata)
        self.alive = [True] * len(self.vectors)
        self.lists = [list(l) for l in index.lists]

    def upsert(self, vector: np.ndarray, meta, doc_id: int | None = None) -> int:
        """Insert a new vector (or replace doc_id) and file it in the list of its nearest centroid. No rebuild."""
        j = int(np.argmin(-2 * self.ivf.centroids @ vector + (self.ivf.centroids ** 2).sum(1)))
        if doc_id is None:
            doc_id = len(self.vectors)
            self.vectors.append(vector); self.meta.append(meta); self.alive.append(True)
        else:
            for l in self.lists:
                if doc_id in l:
                    l.remove(doc_id)
            self.vectors[doc_id], self.meta[doc_id], self.alive[doc_id] = vector, meta, True
        self.lists[j].append(doc_id)
        return doc_id

    def delete(self, doc_id: int) -> None:
        """Mark a vector deleted: it stays in its list but is skipped (a 'tombstone')."""
        self.alive[doc_id] = False

    def _candidates(self, query: np.ndarray, nprobe: int) -> np.ndarray:
        d = -2 * self.ivf.centroids @ query + (self.ivf.centroids ** 2).sum(1)
        probe = np.argsort(d, kind="stable")[:nprobe]
        ids = np.array(sorted(i for j in probe for i in self.lists[j] if self.alive[i]), dtype=int)
        return ids

    def _rank(self, query: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
        if len(ids) == 0:
            return ids
        scores = np.stack([self.vectors[i] for i in ids]) @ query
        return ids[np.argsort(-scores, kind="stable")[:k]]

    def search_post_filter(self, query: np.ndarray, k: int, nprobe: int, wanted, overfetch: int = 1) -> np.ndarray:
        """Take the top k * overfetch of the unfiltered search, then drop results whose metadata does not match."""
        top = self._rank(query, self._candidates(query, nprobe), k * overfetch)
        return np.array([i for i in top if self.meta[i] == wanted][:k], dtype=int)

    def search_pre_filter(self, query: np.ndarray, k: int, nprobe: int, wanted) -> tuple[np.ndarray, int]:
        """Restrict to matching vectors first. If the probed lists hold fewer than k of them, probe more lists.
        Returns (ids, lists probed)."""
        n = nprobe
        while True:
            ids = self._candidates(query, n)
            ids = np.array([i for i in ids if self.meta[i] == wanted], dtype=int)
            if len(ids) >= k or n >= len(self.lists):
                return self._rank(query, ids, k), n
            n = min(len(self.lists), 2 * n)

    def exact_filtered(self, query: np.ndarray, k: int, wanted) -> np.ndarray:
        ids = np.array([i for i in range(len(self.vectors)) if self.alive[i] and self.meta[i] == wanted], dtype=int)
        return self._rank(query, ids, k)


# --------------------------------------------------------------------------- domain shift

DOMAIN2_WORDS = {
    "medicine": "doctor nurse patient clinic fever vaccine surgery diagnosis symptom therapy dose hospital "
                "antibiotic infection scan ward prescription pharmacy cough bandage".split(),
    "law": "judge court lawyer verdict contract plaintiff statute appeal witness jury trial evidence "
           "sentence lawsuit clause attorney defendant ruling tribunal bail".split(),
    "finance": "bank loan interest mortgage stock bond dividend budget invoice audit credit deposit "
               "inflation profit equity broker ledger payroll tariff asset".split(),
}


def make_docs_and_queries(word_lists: dict[str, list[str]], n_docs: int, seed: int, doc_len: int = 8,
                          query_len: int = 3) -> tuple[list[str], list[str], np.ndarray]:
    """Documents of `doc_len` words of one topic plus two filler words; for each, a query of `query_len` of its words.
    Returns (documents, queries, topic index of each)."""
    rng = np.random.default_rng(seed)
    topics = sorted(word_lists)
    docs, queries, labels = [], [], []
    for _ in range(n_docs):
        t = int(rng.integers(len(topics)))
        words = list(rng.choice(word_lists[topics[t]], size=doc_len, replace=False))
        queries.append(" ".join(rng.choice(words, size=query_len, replace=False)))
        docs.append(" ".join(words + list(rng.choice(FILLER, size=2, replace=False))))
        labels.append(t)
    return docs, queries, np.array(labels)


def topic_precision(embed, docs: list[str], queries: list[str], labels: np.ndarray, k: int = 10) -> float:
    """Mean share of a query's top-k documents that have the topic of the query's source document.
    `embed(list[str])` returns unit vectors, so inner product is cosine. Chance is the share of the main topic."""
    D, Q = embed(docs), embed(queries)
    top = np.argsort(-(Q @ D.T), axis=1, kind="stable")[:, :k]
    return float(np.mean(labels[top] == labels[:, None]))

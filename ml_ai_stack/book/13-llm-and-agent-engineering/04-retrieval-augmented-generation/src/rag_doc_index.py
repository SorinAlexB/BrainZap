"""One vector per document, or one per chunk? Document-level indexes for chapter 13.4, Step 7b."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2_rows

from rag_pipeline import Chunk, Doc, normalize


class DocIndex:
    """Rank documents with one of four representations.

    maxchunk: the best score among the document's chunks (chunk-level index, results merged by document)
    whole:    TF-IDF of the entire document text
    lead:     TF-IDF of the title and the first `lead_words` words only
    mean:     the mean of the document's unit-length chunk vectors, scaled back to unit length
    """

    MODES = ("maxchunk", "whole", "lead", "mean")

    def __init__(self, docs: list[Doc], chunks: list[Chunk], mode: str, lead_words: int = 20):
        if mode not in self.MODES:
            raise ValueError(mode)
        self.mode, self.docs = mode, docs
        chunk_texts = [f"{c.title}. {c.text}" for c in chunks]
        self.vectorizer = TfidfVectorizer(sublinear_tf=True).fit(chunk_texts + [f"{d.title}. {d.text}" for d in docs])
        self.chunk_matrix = self.vectorizer.transform(chunk_texts)            # rows have unit length
        self.chunk_doc = np.array([[d.id for d in docs].index(c.doc_id) for c in chunks])
        if mode == "whole":
            self.matrix = self.vectorizer.transform([f"{d.title}. {d.text}" for d in docs])
        elif mode == "lead":
            self.matrix = self.vectorizer.transform([f"{d.title}. {' '.join(d.text.split()[:lead_words])}" for d in docs])
        elif mode == "mean":
            rows = []
            for j in range(len(docs)):
                mean = np.asarray(self.chunk_matrix[self.chunk_doc == j].mean(axis=0))
                rows.append(mean.ravel())
            self.matrix = csr_matrix(l2_rows(np.vstack(rows)))

    def scores(self, query: str) -> np.ndarray:
        q = self.vectorizer.transform([query])
        if self.mode == "maxchunk":
            s = (self.chunk_matrix @ q.T).toarray().ravel()
            out = np.zeros(len(self.docs))
            for j in range(len(self.docs)):
                out[j] = s[self.chunk_doc == j].max()
            return out
        return (self.matrix @ q.T).toarray().ravel()

    def retrieve(self, query: str, k: int) -> list[tuple[Doc, float]]:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        return [(self.docs[i], float(s[i])) for i in order]


def doc_level_metrics(index: DocIndex, items: list[dict], ks=(1, 3)) -> dict:
    """hit@k and MRR over answerable questions; a document is relevant if it contains the gold answer phrase."""
    answerable = [it for it in items if it["answer"] is not None]
    hits = {k: 0 for k in ks}
    rr = []
    for it in answerable:
        ranked = [d for d, _ in index.retrieve(it["q"], len(index.docs))]
        flags = [normalize(it["answer"]) in normalize(d.text) for d in ranked]
        first = flags.index(True) + 1 if any(flags) else None
        rr.append(1 / first if first else 0.0)
        for k in ks:
            hits[k] += any(flags[:k])
    n = len(answerable)
    out = {f"hit@{k}": hits[k] / n for k in ks}
    out["mrr"] = sum(rr) / n
    return out

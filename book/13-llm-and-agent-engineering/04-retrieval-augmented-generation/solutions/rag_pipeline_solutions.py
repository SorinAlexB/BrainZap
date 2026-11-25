"""Reference solutions for the chapter 13.4 exercises."""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_pipeline import (CITATION, SOURCE_LINE, Chunk, Doc, TfidfRetriever, answer_metrics,
                          normalize, split_sentences)


def rank_metrics(flags: list[bool], k: int) -> dict:
    """recall@k, hit@k and reciprocal rank for one ranked list of relevance flags."""
    n_rel = sum(flags)
    found = sum(flags[:k])
    first = flags.index(True) + 1 if n_rel else None
    return {"recall": found / n_rel if n_rel else 0.0, "hit": float(found > 0),
            "rr": 1 / first if first else 0.0}


def k_curve(reader, retriever, items, ks) -> list[tuple[int, float, float]]:
    """(k, answer accuracy, mean context words) for each k."""
    rows = []
    for k in ks:
        m = answer_metrics(reader, retriever, items, k=k, max_context_words=10_000)
        rows.append((k, m["accuracy"], m["mean_context_words"]))
    return rows


def chunk_by_sentences(doc: Doc, n: int, overlap: int = 0) -> list[Chunk]:
    """Windows of n sentences, each starting n - overlap sentences after the last."""
    if not 0 <= overlap < n:
        raise ValueError("need 0 <= overlap < n")
    sents = [s for p in doc.text.split("\n\n") for s in split_sentences(p)]
    step = n - overlap
    out = []
    for i, start in enumerate(range(0, max(len(sents) - overlap, 1), step)):
        out.append(Chunk(f"{doc.id}#{i}", doc.id, doc.title, " ".join(sents[start:start + n])))
    return out


def check_citations(answer: str, messages, item: dict) -> dict:
    """Citation numbers that do not exist, and the share of valid citations containing the gold answer."""
    sources = dict(SOURCE_LINE.findall(messages[-1]["content"]))
    cited = CITATION.findall(answer)
    invalid = [n for n in cited if n not in sources]
    valid = [n for n in cited if n in sources]
    if item.get("answer") is None or not valid:
        precision = None
    else:
        precision = sum(normalize(item["answer"]) in normalize(sources[n]) for n in valid) / len(valid)
    return {"invalid": invalid, "precision": precision}


def light_stem(word: str) -> str:
    """Strip a few English suffixes: buses -> bus, dogs -> dog, riding -> rid, allowed -> allow."""
    rules = (("sses", "ss", 1), ("ses", "s", 2), ("ies", "y", 2), ("ing", "", 3), ("ed", "", 3), ("s", "", 3))
    for suffix, keep, min_stem in rules:
        if word.endswith(suffix) and len(word) - len(suffix) >= min_stem \
                and not (suffix == "s" and word.endswith("ss")):
            return word[: len(word) - len(suffix)] + keep
    return word


def stem_analyzer(text: str) -> list[str]:
    return [light_stem(w) for w in re.findall(r"(?u)\b\w\w+\b", text.lower())]


class StemmedTfidfRetriever(TfidfRetriever):
    """TfidfRetriever whose tokens are lightly stemmed, so 'dog' matches 'dogs'."""

    def __init__(self, chunks: list[Chunk], with_title: bool = True):
        self.chunks = chunks
        texts = [f"{c.title}. {c.text}" if with_title else c.text for c in chunks]
        self.vectorizer = TfidfVectorizer(sublinear_tf=True, analyzer=stem_analyzer)
        self.matrix = self.vectorizer.fit_transform(texts)

"""Advanced retrieval for RAG, from scratch, for chapter 13.5.

- `BM25`: Okapi BM25 with Lucene's non-negative idf.
- `CharNgramRetriever`: TF-IDF over character n-grams, robust to typos.
- `reciprocal_rank_fusion`: combine rankings from several retrievers.
- `LearnedReranker`: a small STAND-IN for a cross-encoder: logistic regression
  on features of each (query, chunk) pair, trained on labelled pairs.
- `ndcg_at_k`, `average_precision`, `evaluate_ranker`: ranking metrics.
- `rewrite_followup`: a STAND-IN for an LLM that rewrites a follow-up
  question into a standalone one using the conversation.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).resolve().parent.parent / "data"

STOPWORDS = set(
    "a an the is are was were be been do does did i my me you your it its of to in on at "
    "for and or but if with from by as how what when where which who can could will would "
    "should may might must much many any there this that these those than then so not no "
    "get have has had".split()
)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str


def load_chunks(path: Path = DATA / "handbook.md", header: str = "title") -> list[Chunk]:
    """One chunk per paragraph of each '## id | Title' section.

    header = "none": the paragraph alone; "title": 'Title. paragraph';
    "context": 'Title. <first sentence of the section>. paragraph', a cheap
    version of adding document context to every chunk.
    """
    chunks = []
    for block in path.read_text(encoding="utf-8").split("\n## ")[1:]:
        head, _, body = block.partition("\n")
        doc_id, _, title = (s.strip() for s in head.partition(" | "))
        paras = [p.strip() for p in body.split("\n\n") if p.strip()]
        first_sentence = re.split(r"(?<=\.)\s", paras[0])[0]
        for n, p in enumerate(paras):
            if header == "none":
                text = p
            elif header == "title":
                text = f"{title}. {p}"
            elif header == "context":
                text = f"{title}. {first_sentence} {p}" if n else f"{title}. {p}"
            else:
                raise ValueError(header)
            chunks.append(Chunk(f"{doc_id}#{n}", doc_id, title, text))
    return chunks


def load_queries(path: Path = DATA / "queries.json") -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def stem(word: str) -> str:
    """A tiny suffix stripper: buses -> bus, dogs -> dog, allowed -> allow."""
    rules = (("sses", "ss", 1), ("ses", "s", 2), ("ies", "y", 2), ("ing", "", 3), ("ed", "", 3), ("s", "", 3))
    for suffix, keep, min_stem in rules:
        if word.endswith(suffix) and len(word) - len(suffix) >= min_stem \
                and not (suffix == "s" and word.endswith("ss")):
            return word[: len(word) - len(suffix)] + keep
    return word


def terms(text: str) -> list[str]:
    """Lowercase word tokens (keeping things like $7.80, 9:30, e-scooters), stopwords removed, stemmed."""
    out = []
    for w in re.findall(r"[a-z0-9$%][a-z0-9$%:.\-]*", text.lower()):
        w = w.rstrip(".:-")
        if w and w not in STOPWORDS:
            out.append(stem(w))
    return out


# ---------------------------------------------------------------- retrievers

class BM25:
    """Okapi BM25.

    score(q, d) = Σ_{t in q} idf(t) · f(t,d)·(k1+1) / (f(t,d) + k1·(1 − b + b·|d|/avgdl))
    idf(t)      = ln(1 + (N − n(t) + 0.5) / (n(t) + 0.5))          (Lucene's form, never negative)
    f(t,d) is the count of t in d, |d| the length of d in terms, n(t) the number
    of documents containing t, N the number of documents.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = [Counter(terms(c.text)) for c in chunks]
        self.len = np.array([sum(tf.values()) for tf in self.tf], dtype=float)
        self.avgdl = float(self.len.mean())
        df = Counter(t for tf in self.tf for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - m + 0.5) / (m + 0.5)) for t, m in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.chunks))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avgdl)
        for t in set(terms(query)):
            if t not in self.idf:
                continue
            f = np.array([tf.get(t, 0) for tf in self.tf], dtype=float)
            out += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return out

    def rank(self, query: str) -> list[int]:
        return list(np.argsort(-self.scores(query), kind="stable"))


class CharNgramRetriever:
    """TF-IDF over character 3- to 5-grams inside word boundaries ('montly' still shares 'mon', 'ly ')."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([c.text for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        return (self.matrix @ self.vec.transform([query]).T).toarray().ravel()

    def rank(self, query: str) -> list[int]:
        return list(np.argsort(-self.scores(query), kind="stable"))


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Fuse rankings: score(d) = Σ_r 1 / (k + rank_r(d)), ranks starting at 1.

    Only ranks are used, so retrievers with incomparable score scales can be
    combined. Ties are broken by the smaller id.
    """
    score: dict[int, float] = {}
    for ranking in rankings:
        for r, doc in enumerate(ranking, start=1):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + r)
    return sorted(score, key=lambda d: (-score[d], d))


def overlap_features(query: str, chunk: Chunk, idf: dict[str, float]) -> list[float]:
    """Features that look at the query and the chunk together.

    coverage:  idf-weighted share of the query's terms that occur in the chunk
    bigrams:   share of the query's adjacent term pairs that occur in the chunk
    proximity: 1 / (1 + extra), where extra is how many more terms than the
               number of matched query terms the shortest window holding all
               of them needs (1.0 when the matches sit next to each other)
    """
    q = terms(query)
    q_set = set(q)
    toks = terms(chunk.text)
    present = q_set & set(toks)
    total = sum(idf.get(t, 1.0) for t in q_set) or 1.0
    coverage = sum(idf.get(t, 1.0) for t in present) / total
    q_bigrams = set(zip(q, q[1:]))
    bigrams = len(q_bigrams & set(zip(toks, toks[1:]))) / max(len(q_bigrams), 1)
    if not present:
        proximity = 0.0
    elif len(present) == 1:
        proximity = 1.0
    else:
        proximity = 1.0 / (1 + _min_window(toks, present) - len(present))
    return [coverage, bigrams, proximity]


class LearnedReranker:
    """A pointwise reranker: logistic regression on (query, chunk) pair features.

    This is the role a cross-encoder plays: score each candidate by looking at
    the query and the chunk together, with weights learned from labelled pairs.
    A cross-encoder learns its features too; here they are hand-made.
    Features per candidate: max-normalised BM25 score, max-normalised
    character n-gram score, 1 / first-stage rank, and `overlap_features`.
    """

    def __init__(self, bm25: BM25, chars: "CharNgramRetriever", C: float = 1.0):
        from sklearn.linear_model import LogisticRegression
        self.bm25, self.chars = bm25, chars
        self.model = LogisticRegression(C=C)

    def features(self, query: str, candidates: list[int]) -> np.ndarray:
        b, c = self.bm25.scores(query), self.chars.scores(query)
        bmax, cmax = b.max() or 1.0, c.max() or 1.0
        rows = []
        for r, i in enumerate(candidates):
            rows.append([b[i] / bmax, c[i] / cmax, 1 / (r + 1),
                         *overlap_features(query, self.bm25.chunks[i], self.bm25.idf)])
        return np.array(rows)

    def fit(self, queries: list[dict], first_stage: Callable[[str], list[int]], depth: int = 10):
        X, y = [], []
        for q in queries:
            cands = first_stage(q["q"])[:depth]
            rel = relevance(self.bm25.chunks, q)
            X.append(self.features(q["q"], cands))
            y += [rel[i] for i in cands]
        self.model.fit(np.vstack(X), y)
        return self

    def rerank(self, query: str, candidates: list[int]) -> list[int]:
        s = self.model.decision_function(self.features(query, candidates))
        return [candidates[j] for j in np.argsort(-s, kind="stable")]


def _min_window(tokens: list[str], needed: set[str]) -> int:
    """Length of the shortest contiguous window of tokens containing every needed term."""
    best, have, left = len(tokens), Counter(), 0
    missing = len(needed)
    for right, t in enumerate(tokens):
        if t in needed:
            have[t] += 1
            if have[t] == 1:
                missing -= 1
        while missing == 0:
            best = min(best, right - left + 1)
            lt = tokens[left]
            if lt in needed:
                have[lt] -= 1
                if have[lt] == 0:
                    missing += 1
            left += 1
    return best


# ---------------------------------------------------------------- metrics

def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def relevance(chunks: list[Chunk], query: dict) -> list[int]:
    """1 for chunks containing the gold answer phrase, else 0."""
    gold = normalize(query["answer"])
    return [int(gold in normalize(c.text)) for c in chunks]


def ndcg_at_k(ranked_rel: list[int], k: int) -> float:
    """nDCG@k = DCG@k / ideal DCG@k with DCG = Σ_{i=1..k} rel_i / log2(i + 1)."""
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(ranked_rel[:k]))
    ideal = sorted(ranked_rel, reverse=True)
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(ranked_rel: list[int], k: int) -> float:
    """Share of the top k that is relevant."""
    return sum(ranked_rel[:k]) / k


def average_precision(ranked_rel: list[int]) -> float:
    """AP of one query: the mean of precision@i over the ranks i of the relevant items, divided by the number of
    relevant items (relevant items that are never retrieved count as precision 0). `ranked_rel` lists 0/1 flags
    for the whole ranking."""
    n_rel = sum(ranked_rel)
    if n_rel == 0:
        return 0.0
    hits, total = 0, 0.0
    for i, r in enumerate(ranked_rel, start=1):
        if r:
            hits += 1
            total += hits / i
    return total / n_rel


def mean_average_precision(per_query_ranked_rel: list[list[int]]) -> float:
    """MAP: the mean of the per-query APs."""
    return sum(average_precision(r) for r in per_query_ranked_rel) / len(per_query_ranked_rel)


def evaluate_ranker(rank_fn: Callable[[str], list[int]], chunks: list[Chunk],
                    queries: list[dict], k: int = 3) -> dict:
    """hit@1, hit@k, MRR, nDCG@k and MAP of a function that maps a query to chunk ids."""
    h1 = hk = mrr = ndcg = ap = 0.0
    for q in queries:
        rel = relevance(chunks, q)
        ranked = [rel[i] for i in rank_fn(q["q"])]
        first = ranked.index(1) + 1 if 1 in ranked else None
        h1 += ranked[0] == 1
        hk += 1 in ranked[:k]
        mrr += 1 / first if first else 0.0
        ndcg += ndcg_at_k(ranked, k)
        ap += average_precision(ranked)
    n = len(queries)
    return {"hit@1": h1 / n, f"hit@{k}": hk / n, "mrr": mrr / n, f"ndcg@{k}": ndcg / n, "map": ap / n}


# ---------------------------------------------------------------- query rewriting

PRONOUNS = {"it", "one", "that", "this", "they", "them", "those"}


def rewrite_followup(history: list[str], followup: str) -> str:
    """Stand-in for an LLM rewriter: make a follow-up question standalone.

    If the follow-up is short or refers back ('And a weekly one?', 'What about
    dogs?'), keep its own words and add the content words of the previous
    question that it does not already contain. A real system asks an LLM:
    'Rewrite the last question so it can be understood without the conversation.'
    """
    if not history:
        return followup
    words = re.findall(r"[a-z0-9$%:.\-]+", followup.lower())
    refers_back = bool(PRONOUNS & set(words)) or len(words) <= 5
    if not refers_back:
        return followup
    own = set(terms(followup))
    prev = [w for w in re.findall(r"[A-Za-z0-9$%:.\-]+", history[-1])
            if w.lower() not in STOPWORDS and stem(w.lower().rstrip("?.")) not in own]
    return f"{followup.rstrip('?')} {' '.join(prev)}".strip()


# Two-turn conversations: (earlier question, follow-up, gold answer of the follow-up).
CONVERSATIONS = [
    ("Can I bring an e-scooter on the train?", "Is it allowed if folded?", "e-scooters are not allowed"),
    ("Do dogs need a muzzle on trains?", "And on buses?", "assistance dogs"),
    ("How much is a weekly pass?", "And the monthly one?", "$82"),
    ("How long is lost property kept?", "What is the fee?", "$5"),
    ("Do young children travel free?", "How many per adult?", "three children"),
    ("Is there compensation when my train is late?", "And for buses?", "Bus delays are not covered"),
    ("How often do night buses run on Fridays?", "And on other nights?", "every 40 minutes"),
    ("Can I get my money back for an unused pass?", "Is there a fee?", "$2 administration fee"),
]

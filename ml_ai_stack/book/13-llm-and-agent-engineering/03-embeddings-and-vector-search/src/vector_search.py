"""Embeddings and vector search from scratch for chapter 13.3.

- `TfidfEmbedder`: sparse bag-of-words vectors (same settings as scikit-learn's
  TfidfVectorizer defaults), returned as dense NumPy arrays.
- `CooccurrenceEmbedder`: small dense embeddings trained from co-occurrence (PPMI + SVD).
- `brute_force_search`: exact top-k by inner product.
- `kmeans` and `IVFIndex`: an inverted-file index for approximate search.
- `recall_at_k`: how many of the true neighbours an approximate search found.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

TOKEN = re.compile(r"(?u)\b\w\w+\b")   # scikit-learn's default token pattern


def tokenize(text: str) -> list[str]:
    """Lowercase tokens of two or more word characters."""
    return TOKEN.findall(text.lower())


def l2_normalize(X: np.ndarray) -> np.ndarray:
    """Scale each row to unit length; all-zero rows stay zero."""
    X = np.asarray(X, dtype=float)
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    return np.divide(X, norms, out=np.zeros_like(X), where=norms > 0)


@dataclass
class TfidfEmbedder:
    """TF-IDF with smoothed idf and L2 normalisation.

    idf(t) = ln((1 + N) / (1 + df(t))) + 1, where N is the number of documents
    and df(t) the number of documents containing term t. A document's vector
    holds count(t) * idf(t) for every vocabulary term, scaled to unit length.
    """

    vocab: dict[str, int] = field(default_factory=dict)
    idf: np.ndarray | None = None

    def fit(self, docs: list[str]) -> "TfidfEmbedder":
        tokenized = [set(tokenize(d)) for d in docs]
        terms = sorted(set().union(*tokenized))
        self.vocab = {t: i for i, t in enumerate(terms)}
        df = np.zeros(len(terms))
        for toks in tokenized:
            for t in toks:
                df[self.vocab[t]] += 1
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        if self.idf is None:
            raise RuntimeError("call fit first")
        X = np.zeros((len(texts), len(self.vocab)))
        for row, text in enumerate(texts):
            for t in tokenize(text):
                if t in self.vocab:            # unseen words are ignored
                    X[row, self.vocab[t]] += 1
        return l2_normalize(X * self.idf)


@dataclass
class CooccurrenceEmbedder:
    """Word vectors from co-occurrence counts, and text vectors as their mean.

    Training: count how often two words appear in the same sentence, turn the
    counts into positive pointwise mutual information (PPMI), and keep the top
    `dim` singular directions: word vectors = U_k * sqrt(S_k). Words used in
    similar sentences get similar vectors. A text's vector is the normalised
    mean of the vectors of its known words.
    """

    dim: int = 16
    vocab: dict[str, int] = field(default_factory=dict)
    vectors: np.ndarray | None = None

    def fit(self, sentences: list[str]) -> "CooccurrenceEmbedder":
        toks = [sorted(set(tokenize(s))) for s in sentences]
        terms = sorted(set().union(*toks))
        self.vocab = {t: i for i, t in enumerate(terms)}
        C = np.zeros((len(terms), len(terms)))
        for ts in toks:
            ids = [self.vocab[t] for t in ts]
            for i in ids:
                for j in ids:
                    if i != j:
                        C[i, j] += 1
        total = C.sum()
        row = C.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log(C * total / (row @ row.T))
        ppmi = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
        u, sv, _ = np.linalg.svd(ppmi)
        self.vectors = u[:, :self.dim] * np.sqrt(sv[:self.dim])
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        if self.vectors is None:
            raise RuntimeError("call fit first")
        out = np.zeros((len(texts), self.vectors.shape[1]))
        for r, text in enumerate(texts):
            ids = [self.vocab[t] for t in tokenize(text) if t in self.vocab]
            if ids:
                out[r] = self.vectors[ids].mean(0)
        return l2_normalize(out)


def brute_force_search(queries: np.ndarray, base: np.ndarray, k: int) -> np.ndarray:
    """Exact top-k rows of `base` by inner product for each query (ties: lower index first)."""
    scores = np.atleast_2d(queries) @ base.T
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def kmeans(X: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd's k-means. Returns (centroids k x d, labels n). Empty clusters get a random point."""
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), size=k, replace=False)].copy()
    labels = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        # squared distance = |x|^2 - 2 x.c + |c|^2; |x|^2 does not change the argmin
        d = -2 * X @ centroids.T + (centroids ** 2).sum(1)
        labels = d.argmin(1)
        for j in range(k):
            members = X[labels == j]
            centroids[j] = members.mean(0) if len(members) else X[rng.integers(len(X))]
    return centroids, labels


@dataclass
class IVFIndex:
    """Inverted-file index: cluster the vectors, search only the nearest clusters.

    `nlist` is the number of clusters; at query time `nprobe` clusters are scanned.
    """

    nlist: int
    seed: int = 0
    centroids: np.ndarray | None = None
    lists: list[np.ndarray] = field(default_factory=list)
    base: np.ndarray | None = None

    def build(self, base: np.ndarray, iters: int = 20) -> "IVFIndex":
        self.base = base
        self.centroids, labels = kmeans(base, self.nlist, iters=iters, seed=self.seed)
        self.lists = [np.flatnonzero(labels == j) for j in range(self.nlist)]
        return self

    def search(self, query: np.ndarray, k: int, nprobe: int = 1) -> tuple[np.ndarray, int]:
        """Return (top-k ids, number of vectors whose score was computed)."""
        if self.centroids is None:
            raise RuntimeError("call build first")
        d = -2 * self.centroids @ query + (self.centroids ** 2).sum(1)
        probe = np.argsort(d, kind="stable")[:nprobe]
        ids = np.concatenate([self.lists[j] for j in probe])
        ids.sort()                              # so ties break by lower id, as in brute force
        scores = self.base[ids] @ query
        top = np.argsort(-scores, kind="stable")[:k]
        return ids[top], len(ids)


def recall_at_k(approx, exact: np.ndarray) -> float:
    """Mean over queries of |approx_i ∩ exact_i| / k, where k = len(exact_i).

    `approx` may be ragged: an approximate search can return fewer than k ids.
    """
    exact = np.atleast_2d(exact)
    if len(approx) != len(exact):
        raise ValueError("one result list per query")
    k = exact.shape[1]
    return float(np.mean([len(set(a) & set(e)) / k for a, e in zip(approx, exact)]))


def make_clustered_data(n: int, dim: int, n_clusters: int, noise: float, seed: int,
                        centre_seed: int | None = None) -> np.ndarray:
    """Unit vectors scattered around random cluster centres: a stand-in for real embeddings.

    The centres come from `centre_seed` (default: `seed`). Give a base set and a query set the
    same `centre_seed` and different `seed` values to draw queries from the base's distribution.
    """
    rng = np.random.default_rng(seed)
    own = rng.normal(size=(n_clusters, dim))                  # always drawn, so streams do not depend on centre_seed
    if centre_seed is not None:
        own = np.random.default_rng(centre_seed).normal(size=(n_clusters, dim))
    centres = l2_normalize(own)
    which = rng.integers(n_clusters, size=n)
    return l2_normalize(centres[which] + noise * rng.normal(size=(n, dim)) / math.sqrt(dim))


# A tiny corpus with four topics, for the text examples.
CORPUS = [
    "Simmer the tomato sauce slowly and season it with basil.",
    "Knead the bread dough and let it rise for an hour.",
    "Roast the vegetables in a hot oven until golden.",
    "Whisk the eggs with sugar before folding in the flour.",
    "A sharp knife makes chopping onions safer and faster.",
    "Taste the soup and add salt and pepper as needed.",
    "The telescope revealed rings around the distant planet.",
    "A comet's tail always points away from the sun.",
    "Astronomers measured the light from a faraway galaxy.",
    "The moon's gravity causes the ocean tides on Earth.",
    "Mars has two small moons and a thin atmosphere.",
    "A star collapses into a black hole when its fuel runs out.",
    "The striker scored a goal in the final minute of the match.",
    "Our goalkeeper saved a penalty in the second half.",
    "The coach changed tactics and the team pressed higher.",
    "Fans cheered as the referee blew the final whistle.",
    "The midfielder passed the ball through the defence.",
    "The league table changed after the weekend matches.",
    "The function returns a list of sorted integers.",
    "Use a dictionary to look up values by key quickly.",
    "The compiler reported a syntax error on line ten.",
    "Write unit tests before you refactor the code.",
    "A loop iterates over every element of the array.",
    "The program crashed because a variable was never defined.",
]
TOPICS = ["cooking"] * 6 + ["astronomy"] * 6 + ["football"] * 6 + ["programming"] * 6


# Topic word lists used to generate a synthetic training corpus for the
# co-occurrence embedder. Real embedding models learn from billions of words;
# this tiny generator only makes the distributional idea visible.
TOPIC_WORDS = {
    "cooking": "simmer tomato sauce season basil knead bread dough rise roast vegetables oven "
               "golden whisk eggs sugar flour knife chopping onions taste soup salt pepper "
               "bake cake recipe kitchen boil pan".split(),
    "astronomy": "telescope rings planet comet tail sun astronomers light galaxy moon gravity "
                 "tides mars moons atmosphere star black hole orbit space universe rocket "
                 "jupiter saturn sky".split(),
    "football": "striker scored goal match goalkeeper saved penalty coach tactics team fans "
                "cheered referee whistle midfielder ball defence league weekend game won "
                "player stadium season".split(),
    "programming": "function returns list sorted integers dictionary values key compiler "
                   "syntax error line unit tests refactor code loop iterates array program "
                   "crashed variable defined bug python debug".split(),
}
FILLER = "the a and with in of to it is was for on very then new".split()


def make_training_corpus(n_sentences: int = 400, words_per_sentence: int = 6,
                         seed: int = 0) -> list[str]:
    """Synthetic sentences: several words from one topic plus filler words."""
    rng = np.random.default_rng(seed)
    topics = sorted(TOPIC_WORDS)
    out = []
    for _ in range(n_sentences):
        words = list(rng.choice(TOPIC_WORDS[topics[rng.integers(len(topics))]],
                                size=words_per_sentence, replace=False))
        words += list(rng.choice(FILLER, size=2, replace=False))
        rng.shuffle(words)
        out.append(" ".join(words))
    return out

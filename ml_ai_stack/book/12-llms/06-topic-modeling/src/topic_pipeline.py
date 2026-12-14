"""Topic modeling on a small synthetic corpus: LDA (collapsed Gibbs), c-TF-IDF and a BERTopic-style pipeline.

Chapter 12.6. Reuses the toy language of chapter 12.3 and the sentence embedder of chapter 12.5.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

_BOOK = Path(__file__).resolve().parents[2]
for _d in ("03-encoder-models-bert", "05-training-embedding-models"):
    _p = str(_BOOK / _d / "src")
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np  # noqa: E402

from toy_topics import FILLERS, FUNCTION_WORDS, TOPIC_NAMES, WORD_TOPIC, sentence  # noqa: E402

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "topic_docs.json"
STOP_WORDS = sorted(set(FILLERS) | set(FUNCTION_WORDS))


def make_corpus(n_docs: int = 240, sents_per_doc: int = 8, alpha: float = 0.3, seed: int = 0) -> dict:
    """Documents generated like LDA assumes: each document draws topic proportions theta ~ Dirichlet(alpha),
    and each of its sentences picks a topic from theta and is written by the toy language of 12.3.

    Returns {"docs": [text, ...], "theta": [[p_food, p_sport, ...], ...] (true proportions of sentences),
    "topics": [names]}. theta holds the realised share of sentences per topic, not the Dirichlet draw.
    """
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    docs, thetas = [], []
    for _ in range(n_docs):
        draw = nrng.dirichlet([alpha] * len(TOPIC_NAMES))
        sents, counts = [], [0] * len(TOPIC_NAMES)
        for _ in range(sents_per_doc):
            t = int(nrng.choice(len(TOPIC_NAMES), p=draw))
            counts[t] += 1
            sents.append(" ".join(sentence(rng, TOPIC_NAMES[t])))
        docs.append(". ".join(sents) + ".")
        thetas.append([c / sents_per_doc for c in counts])
    return {"docs": docs, "theta": thetas, "topics": TOPIC_NAMES}


def load_corpus() -> dict:
    """The bundled corpus (data/topic_docs.json), written by `make_corpus(seed=0)`."""
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


def dominant_topic(theta) -> np.ndarray:
    return np.asarray(theta).argmax(1)


# ---------------------------------------------------------------- LDA by collapsed Gibbs sampling

from scipy.special import gammaln  # noqa: E402


class GibbsLDA:
    """Latent Dirichlet allocation fitted by collapsed Gibbs sampling (Griffiths and Steyvers 2004).

    Every token has a topic z. One sweep resamples each z from
        p(z = k | everything else)  proportional to  (n_dk + alpha) * (n_kw + beta) / (n_k + V * beta)
    with the token's own count removed first. n_dk counts tokens of document d in topic k, n_kw counts
    word w in topic k, n_k = sum_w n_kw.
    """

    def __init__(self, n_topics: int, alpha: float = 0.3, beta: float = 0.1, seed: int = 0):
        self.K, self.alpha, self.beta, self.seed = n_topics, alpha, beta, seed

    def fit(self, docs: list[list[int]], vocab_size: int, sweeps: int = 100) -> "GibbsLDA":
        K, V, a, b = self.K, vocab_size, self.alpha, self.beta
        rng = np.random.default_rng(self.seed)
        self.docs, self.V = docs, V
        self.z = [rng.integers(0, K, len(d)) for d in docs]
        self.n_dk = np.zeros((len(docs), K))
        self.n_kw = np.zeros((K, V))
        self.n_k = np.zeros(K)
        for d, (doc, zs) in enumerate(zip(docs, self.z)):
            for w, k in zip(doc, zs):
                self.n_dk[d, k] += 1
                self.n_kw[k, w] += 1
                self.n_k[k] += 1
        self.log_likelihood_trace = [self.log_likelihood()]
        for _ in range(sweeps):
            u = rng.random(sum(len(d) for d in docs))
            i = 0
            for d, (doc, zs) in enumerate(zip(docs, self.z)):
                n_dk = self.n_dk[d]
                for j, w in enumerate(doc):
                    k = zs[j]
                    n_dk[k] -= 1
                    self.n_kw[k, w] -= 1
                    self.n_k[k] -= 1
                    p = (n_dk + a) * (self.n_kw[:, w] + b) / (self.n_k + V * b)
                    k = int(np.searchsorted(np.cumsum(p), u[i] * p.sum()))
                    k = min(k, K - 1)
                    i += 1
                    zs[j] = k
                    n_dk[k] += 1
                    self.n_kw[k, w] += 1
                    self.n_k[k] += 1
            self.log_likelihood_trace.append(self.log_likelihood())
        return self

    def log_likelihood(self) -> float:
        """log p(w | z) with the topic-word distributions integrated out (up to a constant in z)."""
        V, b = self.V, self.beta
        return float((self.K * (gammaln(V * b) - V * gammaln(b))
                      + gammaln(self.n_kw + b).sum() - gammaln(self.n_k + V * b).sum()))

    @property
    def phi(self) -> np.ndarray:
        """Topic-word distributions, shape (K, V): posterior mean (n_kw + beta) / (n_k + V beta)."""
        return (self.n_kw + self.beta) / (self.n_k[:, None] + self.V * self.beta)

    @property
    def theta(self) -> np.ndarray:
        """Document-topic distributions, shape (D, K): (n_dk + alpha) / (n_d + K alpha)."""
        return (self.n_dk + self.alpha) / (self.n_dk.sum(1, keepdims=True) + self.K * self.alpha)


# ---------------------------------------------------------------- c-TF-IDF and the BERTopic-style steps

def ctfidf(class_counts: np.ndarray) -> np.ndarray:
    """Class-based TF-IDF (Grootendorst 2022).

    class_counts[c, t] is how often word t occurs in all documents of class (cluster) c put together.
        W[c, t] = tf[c, t] * log(1 + A / f[t])
    with tf the raw count in the class, f[t] = sum_c class_counts[c, t] the count of t over all classes and
    A the average total number of words per class. A word used by every class gets a small weight,
    a word concentrated in one class a large one.
    """
    counts = np.asarray(class_counts, dtype=float)
    f = counts.sum(axis=0)
    A = counts.sum(axis=1).mean()
    idf = np.log1p(A / np.maximum(f, 1e-12))
    return counts * idf


def class_counts(X, labels: np.ndarray, n_classes: int | None = None) -> np.ndarray:
    """Sum the document-term counts X (D x V) of the documents in each class. Label -1 (noise) is skipped."""
    labels = np.asarray(labels)
    classes = sorted(set(labels.tolist()) - {-1}) if n_classes is None else list(range(n_classes))
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    return np.vstack([X[labels == c].sum(0) for c in classes])


def top_words(weights: np.ndarray, vocab: np.ndarray, n: int = 8) -> list[list[str]]:
    return [list(vocab[row.argsort()[::-1][:n]]) for row in weights]


def match_topics(sim: np.ndarray) -> np.ndarray:
    """Hungarian matching: for each row (found topic) the column (true topic) maximising total similarity."""
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-sim)
    out = np.full(sim.shape[0], -1)
    out[r] = c
    return out


def split_sentences(doc: str) -> list[list[str]]:
    """The documents of `make_corpus` are sentences joined by '. ' and ended by '.'."""
    return [s.split() for s in doc.rstrip(".").split(". ")]


def embed_documents(model, vocab, docs: list[str], max_len: int = 12) -> np.ndarray:
    """One unit vector per document: the mean of its sentence embeddings, renormalised.
    `model` is a SentenceEncoder (chapter 12.5): mean pooling over tokens, L2-normalised."""
    import torch
    from contrastive_embed import embed
    out = []
    for d in docs:
        e = embed(model, torch.tensor([vocab.encode(s, max_len) for s in split_sentences(d)]))
        out.append(torch.nn.functional.normalize(e.mean(0), dim=0))
    return torch.stack(out).numpy()


def npmi_coherence(words: list[str], X, vocab_index: dict[str, int]) -> float:
    """Mean normalised pointwise mutual information over all pairs of `words`, with probabilities
    estimated as document frequencies: NPMI(a, b) = log(p(a,b) / (p(a) p(b))) / -log p(a,b).
    Ranges from -1 to 1; pairs that never co-occur count as -1, as is usual.
    """
    B = (X.toarray() if hasattr(X, "toarray") else np.asarray(X)) > 0
    D = B.shape[0]
    scores = []
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            a, b = B[:, vocab_index[words[i]]], B[:, vocab_index[words[j]]]
            pab, pa, pb = (a & b).sum() / D, a.sum() / D, b.sum() / D
            if pab == 0:
                scores.append(-1.0)
            else:
                scores.append(float(np.log(pab / (pa * pb)) / -np.log(pab)))
    return float(np.mean(scores))


def topic_purity(words: list[str]) -> float:
    """Share of the words that belong to the most common true topic of the toy language."""
    topics = [WORD_TOPIC[w] for w in words if w in WORD_TOPIC]
    return max(topics.count(t) for t in set(topics)) / len(words) if topics else 0.0

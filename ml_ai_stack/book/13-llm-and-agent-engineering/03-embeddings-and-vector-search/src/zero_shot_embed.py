"""Zero-shot classification with label embeddings (chapter 13.3, Step 5)."""
from __future__ import annotations

import numpy as np

from vector_search import FILLER, TOPIC_WORDS

TOPIC_ORDER = sorted(TOPIC_WORDS)


def make_labelled_docs(n: int, seed: int, mix: float = 0.25) -> tuple[list[str], np.ndarray]:
    """n eight-word documents: six words from one topic, each swapped with probability `mix` for a word of another
    topic, plus two filler words. Returns (texts, topic index into TOPIC_ORDER)."""
    rng = np.random.default_rng(seed)
    texts, labels = [], []
    for _ in range(n):
        t = int(rng.integers(len(TOPIC_ORDER)))
        other = int(rng.choice([i for i in range(len(TOPIC_ORDER)) if i != t]))
        k = int(rng.binomial(6, mix))
        words = (list(rng.choice(TOPIC_WORDS[TOPIC_ORDER[t]], size=6 - k, replace=False))
                 + list(rng.choice(TOPIC_WORDS[TOPIC_ORDER[other]], size=k, replace=False))
                 + list(rng.choice(FILLER, size=2, replace=False)))
        rng.shuffle(words)
        texts.append(" ".join(words))
        labels.append(t)
    return texts, np.array(labels)


def zero_shot_predict(doc_vectors: np.ndarray, label_vectors: np.ndarray) -> np.ndarray:
    """Index of the label vector with the highest cosine (inner product of unit vectors) for every document."""
    return (doc_vectors @ label_vectors.T).argmax(axis=1)


def zero_shot_predict_loop(doc_vectors: np.ndarray, label_vectors: np.ndarray) -> np.ndarray:
    """The same with explicit loops, for checking."""
    out = []
    for d in doc_vectors:
        best, best_score = 0, -np.inf
        for j, l in enumerate(label_vectors):
            s = float(sum(a * b for a, b in zip(d, l)))
            if s > best_score:
                best, best_score = j, s
        out.append(best)
    return np.array(out)


def confusion_matrix(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows are the true class, columns the predicted class."""
    m = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(m, (y, pred), 1)
    return m

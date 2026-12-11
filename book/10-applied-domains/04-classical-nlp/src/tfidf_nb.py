"""Classical NLP from scratch: tokenization, n-grams, bag of words, TF-IDF, naive Bayes (chapter 10.4).

The tokenizer, the IDF smoothing and the normalisation follow scikit-learn's
CountVectorizer / TfidfVectorizer defaults exactly, so the results can be
compared number for number.
"""
from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")   # sklearn's default: words of 2+ word characters


def load_reviews(path: str | Path = "data/reviews.tsv") -> tuple[list[str], list[str], list[str], list[str]]:
    """Return (train_texts, train_labels, test_texts, test_labels).

    The file holds pairs of reviews (one positive, one negative); every fourth
    pair goes to the test set, so both sets are balanced.
    """
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    tr_x, tr_y, te_x, te_y = [], [], [], []
    for i, r in enumerate(rows):
        if (i // 2) % 4 == 3:
            te_x.append(r["text"]); te_y.append(r["label"])
        else:
            tr_x.append(r["text"]); tr_y.append(r["label"])
    return tr_x, tr_y, te_x, te_y


def tokenize(text: str) -> list[str]:
    """Lowercase, then keep runs of 2 or more word characters (letters, digits, underscore)."""
    return TOKEN_PATTERN.findall(text.lower())


def ngrams(tokens: list[str], n_min: int = 1, n_max: int = 1) -> list[str]:
    """All word n-grams with n_min <= n <= n_max, joined by single spaces, in sklearn's order."""
    out = []
    for n in range(n_min, n_max + 1):
        out.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return out


def build_vocabulary(docs: list[str], ngram_range=(1, 1), min_df: int = 1) -> dict[str, int]:
    """Map each term that occurs in at least `min_df` documents to a column, sorted alphabetically."""
    df = Counter()
    for d in docs:
        df.update(set(ngrams(tokenize(d), *ngram_range)))
    terms = sorted(t for t, c in df.items() if c >= min_df)
    return {t: j for j, t in enumerate(terms)}


def count_matrix(docs: list[str], vocab: dict[str, int], ngram_range=(1, 1)) -> np.ndarray:
    """Bag of words: X[i, j] = number of times term j occurs in document i (unknown terms dropped)."""
    X = np.zeros((len(docs), len(vocab)), dtype=np.int64)
    for i, d in enumerate(docs):
        for t in ngrams(tokenize(d), *ngram_range):
            j = vocab.get(t)
            if j is not None:
                X[i, j] += 1
    return X


def inverse_document_frequency(counts: np.ndarray, smooth: bool = True) -> np.ndarray:
    """idf(t) = ln((1 + n) / (1 + df(t))) + 1 if smooth, else ln(n / df(t)) + 1.

    n is the number of documents and df(t) the number of documents containing t.
    The "+ 1" outside the log keeps terms that occur in every document from
    getting weight 0.
    """
    n = counts.shape[0]
    df = (counts > 0).sum(axis=0)
    if smooth:
        return np.log((1 + n) / (1 + df)) + 1
    return np.log(n / df) + 1


def tfidf_transform(counts: np.ndarray, idf: np.ndarray, sublinear_tf: bool = False,
                    norm: str | None = "l2") -> np.ndarray:
    """TF-IDF: (raw count, or 1 + ln(count) if sublinear) * idf, then each row scaled to unit length."""
    tf = counts.astype(float)
    if sublinear_tf:
        tf = np.where(tf > 0, 1 + np.log(np.where(tf > 0, tf, 1)), 0.0)
    X = tf * idf
    if norm == "l2":
        lengths = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.where(lengths == 0, 1, lengths)
    elif norm is not None:
        raise ValueError("norm must be 'l2' or None")
    return X


def cosine_similarity_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosine similarity of every row of A with every row of B (zero rows give 0)."""
    na = np.linalg.norm(A, axis=1, keepdims=True)
    nb = np.linalg.norm(B, axis=1, keepdims=True)
    return (A / np.where(na == 0, 1, na)) @ (B / np.where(nb == 0, 1, nb)).T


class MultinomialNaiveBayes:
    """Multinomial naive Bayes with additive (Laplace / Lidstone) smoothing alpha.

    log P(c | d) = log P(c) + sum_j x_j log theta_cj + const, with
    theta_cj = (N_cj + alpha) / (N_c + alpha * V), N_cj the count of term j in
    the training documents of class c, N_c = sum_j N_cj, and V the vocabulary size.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: np.ndarray, y) -> "MultinomialNaiveBayes":
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        counts = np.stack([X[y == c].sum(axis=0) for c in self.classes_]).astype(float)
        self.class_log_prior_ = np.log(np.array([(y == c).mean() for c in self.classes_]))
        smoothed = counts + self.alpha
        self.feature_log_prob_ = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        """log P(c) + log P(d | c) up to a constant, shape (n_docs, n_classes)."""
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        jll = self.joint_log_likelihood(X)
        jll = jll - jll.max(axis=1, keepdims=True)          # log-sum-exp trick
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.joint_log_likelihood(X).argmax(axis=1)]


def top_terms(nb: MultinomialNaiveBayes, vocab: dict[str, int], k: int = 5) -> dict[str, list[str]]:
    """Terms with the largest log-ratio log theta_cj - log theta_c'j for each of two classes."""
    terms = np.array(sorted(vocab, key=vocab.get))
    ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    order = np.argsort(ratio, kind="stable")
    return {str(nb.classes_[0]): terms[order[:k]].tolist(),
            str(nb.classes_[1]): terms[order[::-1][:k]].tolist()}


def bigram_lm_prob(tokens: list[str], corpus_tokens: list[list[str]], k: float = 1.0) -> float:
    """Add-k smoothed bigram probability of a token sequence (with <s> and </s> markers)."""
    uni, bi = Counter(), Counter()
    vocab = {"</s>"}
    for sent in corpus_tokens:
        s = ["<s>"] + sent + ["</s>"]
        vocab.update(sent)
        uni.update(s[:-1])
        bi.update(zip(s[:-1], s[1:]))
    s = ["<s>"] + tokens + ["</s>"]
    v = len(vocab)
    logp = sum(math.log((bi[(a, b)] + k) / (uni[a] + k * v)) for a, b in zip(s[:-1], s[1:]))
    return math.exp(logp)

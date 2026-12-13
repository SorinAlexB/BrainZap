"""Naive Bayes classifiers from scratch: Gaussian, multinomial and Bernoulli.

All three share one recipe. Fit estimates a class prior P(y) and, per class and
feature, the parameters of a simple distribution. Prediction adds log P(y) to the
sum of per-feature log-likelihoods and normalizes with log-sum-exp.
"""
from __future__ import annotations

import re

import numpy as np


def logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    """log(sum(exp(a))) along `axis`, computed without overflow or underflow."""
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):  # all -inf gives log(0) = -inf on purpose
        return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


class _NaiveBayesBase:
    """Shared prediction code. Subclasses implement `joint_log_likelihood`."""

    classes_: np.ndarray
    class_log_prior_: np.ndarray

    def joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def predict_log_proba(self, X) -> np.ndarray:
        """log P(y = c | x), shape (n_samples, n_classes)."""
        jll = self.joint_log_likelihood(np.asarray(X, dtype=float))
        return jll - logsumexp(jll, axis=1)[:, None]

    def predict_proba(self, X) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> np.ndarray:
        jll = self.joint_log_likelihood(np.asarray(X, dtype=float))
        return self.classes_[np.argmax(jll, axis=1)]

    def score(self, X, y) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))


class GaussianNB(_NaiveBayesBase):
    """Naive Bayes with a normal distribution per class and feature.

    `var_smoothing` adds var_smoothing * (largest feature variance) to every
    variance, which keeps constant features from giving a zero variance.
    """

    def __init__(self, var_smoothing: float = 1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y) -> "GaussianNB":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        k, d = len(self.classes_), X.shape[1]
        self.epsilon_ = self.var_smoothing * X.var(axis=0).max()
        self.class_count_ = np.bincount(y_idx, minlength=k).astype(float)
        self.theta_ = np.zeros((k, d))
        self.var_ = np.zeros((k, d))
        for c in range(k):
            Xc = X[y_idx == c]
            self.theta_[c] = Xc.mean(axis=0)
            self.var_[c] = Xc.var(axis=0) + self.epsilon_
        self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())
        return self

    def partial_fit(self, X, y, classes=None) -> "GaussianNB":
        """Update the model with a new batch (running means and variances)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if not hasattr(self, "classes_"):
            self.classes_ = np.unique(classes if classes is not None else y)
            k, d = len(self.classes_), X.shape[1]
            self.class_count_ = np.zeros(k)
            self.theta_ = np.zeros((k, d))
            self.var_ = np.zeros((k, d))
            self.epsilon_ = 0.0
        # Remove the old smoothing, merge the batch statistics, add smoothing back.
        self.var_ = self.var_ - self.epsilon_
        new_eps = self.var_smoothing * X.var(axis=0).max()
        for c, label in enumerate(self.classes_):
            Xc = X[y == label]
            if len(Xc) == 0:
                continue
            n_old, n_new = self.class_count_[c], float(len(Xc))
            mu_new, var_new = Xc.mean(axis=0), Xc.var(axis=0)
            n = n_old + n_new
            mu = (n_old * self.theta_[c] + n_new * mu_new) / n
            # Chan, Golub and LeVeque: merge two (count, mean, variance) summaries.
            ss = (n_old * self.var_[c] + n_new * var_new
                  + n_old * n_new / n * (self.theta_[c] - mu_new) ** 2)
            self.theta_[c], self.var_[c], self.class_count_[c] = mu, ss / n, n
        self.epsilon_ = max(self.epsilon_, new_eps)
        self.var_ = self.var_ + self.epsilon_
        self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())
        return self

    def joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        # log N(x; mu, var) = -0.5 * (log(2 pi var) + (x - mu)^2 / var), summed over features.
        diff2 = (X[:, None, :] - self.theta_[None, :, :]) ** 2
        ll = -0.5 * (np.log(2 * np.pi * self.var_)[None] + diff2 / self.var_[None])
        return self.class_log_prior_[None, :] + ll.sum(axis=2)


class MultinomialNB(_NaiveBayesBase):
    """Naive Bayes for count features (word counts) with additive smoothing `alpha`.

    alpha = 1 is Laplace smoothing; 0 < alpha < 1 is Lidstone smoothing.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y) -> "MultinomialNB":
        X = np.asarray(X, dtype=float)
        if np.any(X < 0):
            raise ValueError("MultinomialNB needs non-negative counts")
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        k, d = len(self.classes_), X.shape[1]
        self.class_count_ = np.bincount(y_idx, minlength=k).astype(float)
        self.feature_count_ = np.zeros((k, d))
        for c in range(k):
            self.feature_count_[c] = X[y_idx == c].sum(axis=0)
        self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())
        with np.errstate(divide="ignore"):  # alpha = 0 gives log(0) = -inf on purpose
            smoothed = self.feature_count_ + self.alpha
            self.feature_log_prob_ = (np.log(smoothed)
                                      - np.log(smoothed.sum(axis=1, keepdims=True)))
        return self

    def joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        # Sum_j x_j log theta_cj, with the convention 0 * (-inf) = 0 (a word that is absent).
        flp = self.feature_log_prob_
        out = np.zeros((X.shape[0], len(self.classes_)))
        with np.errstate(invalid="ignore"):
            for c in range(len(self.classes_)):
                out[:, c] = np.where(X > 0, X * flp[c][None, :], 0.0).sum(axis=1)
        return self.class_log_prior_[None, :] + out

    def linear_form(self) -> tuple[np.ndarray, np.ndarray]:
        """(W, b) with log joint = X @ W.T + b: multinomial NB is a linear classifier."""
        return self.feature_log_prob_, self.class_log_prior_


class BernoulliNB(_NaiveBayesBase):
    """Naive Bayes for binary features: counts are turned into present / absent.

    Unlike the multinomial model it also penalizes a word for being ABSENT.
    """

    def __init__(self, alpha: float = 1.0, binarize: float | None = 0.0):
        self.alpha = alpha
        self.binarize = binarize

    def _bin(self, X: np.ndarray) -> np.ndarray:
        return (X > self.binarize).astype(float) if self.binarize is not None else X

    def fit(self, X, y) -> "BernoulliNB":
        X = self._bin(np.asarray(X, dtype=float))
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        k = len(self.classes_)
        self.class_count_ = np.bincount(y_idx, minlength=k).astype(float)
        self.feature_count_ = np.vstack([X[y_idx == c].sum(axis=0) for c in range(k)])
        self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())
        # P(word present | class) = (docs with word + alpha) / (docs + 2 alpha)
        self.p_ = (self.feature_count_ + self.alpha) / (self.class_count_[:, None] + 2 * self.alpha)
        return self

    def joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        X = self._bin(X)
        ll = X @ np.log(self.p_).T + (1 - X) @ np.log1p(-self.p_).T
        return self.class_log_prior_[None, :] + ll


# ---------------------------------------------------------------- text helpers

def tokenize(text: str) -> list[str]:
    """Lower-case and split on runs of letters (apostrophes and digits are dropped)."""
    return re.findall(r"[a-z]+", text.lower())


def count_matrix(docs: list[str], vocabulary: list[str] | None = None):
    """Bag-of-words counts. Returns (X, vocabulary); unknown words are ignored."""
    tokens = [tokenize(d) for d in docs]
    if vocabulary is None:
        vocabulary = sorted({w for t in tokens for w in t})
    index = {w: i for i, w in enumerate(vocabulary)}
    X = np.zeros((len(docs), len(vocabulary)))
    for r, t in enumerate(tokens):
        for w in t:
            if w in index:
                X[r, index[w]] += 1
    return X, vocabulary


def make_topic_corpus(n_docs: int, vocab_size: int = 60, n_topics: int = 3, doc_len: int = 40,
                      concentration: float = 0.3, seed: int = 0):
    """Synthetic documents: each topic has a Dirichlet-drawn word distribution and
    each document is `doc_len` words drawn from its topic. Returns (counts, labels)."""
    rng = np.random.default_rng(seed)
    topics = rng.dirichlet(np.full(vocab_size, concentration), size=n_topics)
    y = rng.integers(0, n_topics, size=n_docs)
    X = np.vstack([rng.multinomial(doc_len, topics[c]) for c in y]).astype(float)
    return X, y


def log_loss(y, proba: np.ndarray, classes: np.ndarray) -> float:
    """Mean negative log probability of the true class."""
    idx = np.searchsorted(classes, np.asarray(y))
    p = np.clip(proba[np.arange(len(idx)), idx], 1e-15, 1.0)
    return float(-np.mean(np.log(p)))

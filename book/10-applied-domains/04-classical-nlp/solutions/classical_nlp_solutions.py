"""Solutions to the exercises of chapter 10.4 Classical NLP: n-grams, TF-IDF."""
from __future__ import annotations

import math
import re

import numpy as np
from sklearn.utils import murmurhash3_32

from tfidf_nb import (MultinomialNaiveBayes, build_vocabulary, count_matrix, inverse_document_frequency,
                      tfidf_transform)

# Exercise 1 -------------------------------------------------------------------

HAND_DOCS = ["good phone", "bad phone", "good good battery"]


def hand_tfidf() -> dict[str, float]:
    """TF-IDF weights of the third document "good good battery", computed by hand.

    n = 3. df: bad 1, battery 1, good 2, phone 2.
    idf(battery) = ln(4/2) + 1 = 1.693147, idf(good) = ln(4/3) + 1 = 1.287682.
    Raw weights: good 2 * 1.287682 = 2.575364, battery 1.693147.
    Length sqrt(2.575364**2 + 1.693147**2) = 3.082085.
    Normalised: good 0.835592, battery 0.549351. The repeated word "good" outweighs
    the rarer "battery" because tf is a raw count.
    """
    good = 2 * (math.log(4 / 3) + 1)
    battery = math.log(4 / 2) + 1
    length = math.hypot(good, battery)
    return {"good": good / length, "battery": battery / length}


# Exercise 2 -------------------------------------------------------------------

def bootstrap_accuracy_ci(correct, n_boot: int = 10_000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for accuracy from a 0/1 vector of per-example correctness.

    With 30 of 40 right the interval is about (0.60, 0.88): far too wide to tell 0.750
    from 0.775, which differ by one review.
    """
    correct = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(axis=1)
    lo, hi = np.quantile(accs, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def cv_accuracy(texts: list[str], labels: list[str], ngram_range=(1, 1), binary: bool = False,
                k: int = 5) -> np.ndarray:
    """k-fold cross-validated accuracy of naive Bayes, keeping each review pair in one fold.

    Documents 2j and 2j + 1 are a pair (same product, opposite labels), and pair j goes
    to fold j % k. Splitting a pair would put a test review's topic words in training
    with the opposite label, which drags accuracy below chance. The vocabulary is
    rebuilt on each training fold, so no test document leaks into it.
    """
    texts, labels = list(texts), np.asarray(labels)
    accs = []
    for f in range(k):
        test = (np.arange(len(texts)) // 2) % k == f
        tr = [t for t, m in zip(texts, test) if not m]
        te = [t for t, m in zip(texts, test) if m]
        v = build_vocabulary(tr, ngram_range)
        Xtr, Xte = count_matrix(tr, v, ngram_range), count_matrix(te, v, ngram_range)
        if binary:
            Xtr, Xte = (Xtr > 0).astype(int), (Xte > 0).astype(int)
        nb = MultinomialNaiveBayes().fit(Xtr, labels[~test])
        accs.append((nb.predict(Xte) == labels[test]).mean())
    return np.array(accs)


# Exercise 3 -------------------------------------------------------------------

_WHITESPACE = re.compile(r"\s\s+")


def char_wb_ngrams(text: str, n_min: int = 2, n_max: int = 4) -> list[str]:
    """Character n-grams inside word boundaries, as scikit-learn's analyzer="char_wb".

    Each whitespace-separated word is lowercased and padded with one space on each
    side; a word shorter than n contributes itself once and stops longer n.
    """
    out = []
    for w in _WHITESPACE.sub(" ", text.lower()).split():
        w = " " + w + " "
        for n in range(n_min, n_max + 1):
            offset = 0
            out.append(w[offset:offset + n])
            while offset + n < len(w):
                offset += 1
                out.append(w[offset:offset + n])
            if offset == 0:
                break
    return out


def char_cosine(a: str, b: str, n_min: int = 2, n_max: int = 4) -> float:
    """Cosine similarity of the character n-gram count vectors of two strings.

    For "battery" and "battrey" with char_wb n-grams of length 2 to 4 it is 0.476,
    because they share most of their short n-grams. With word features it is 0:
    the two strings are different words, so they share no column at all.
    """
    from collections import Counter
    ca, cb = Counter(char_wb_ngrams(a, n_min, n_max)), Counter(char_wb_ngrams(b, n_min, n_max))
    dot = sum(ca[g] * cb[g] for g in ca)
    return dot / math.sqrt(sum(v * v for v in ca.values()) * sum(v * v for v in cb.values()))


# Exercise 4 -------------------------------------------------------------------

def hashing_vectorize(docs: list[str], n_features: int = 2 ** 10, alternate_sign: bool = True) -> np.ndarray:
    """Feature hashing as scikit-learn's HashingVectorizer (default tokenizer, l2 norm).

    Term t goes to column |h(t)| mod n_features, where h is signed 32-bit MurmurHash3
    with seed 0, and adds sign(h) (+1 if h >= 0) when alternate_sign is True. No
    vocabulary is stored, so the vectorizer needs no fit and new words cost nothing;
    the price is collisions: different terms can share a column.
    """
    from tfidf_nb import tokenize
    X = np.zeros((len(docs), n_features))
    for i, d in enumerate(docs):
        for t in tokenize(d):
            h = murmurhash3_32(t, seed=0, positive=False)
            j = (2147483647 - (n_features - 1)) % n_features if h == -2 ** 31 else abs(h) % n_features
            X[i, j] += (1 if h >= 0 else -1) if alternate_sign else 1
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norms == 0, 1, norms)


def expected_collisions(n_terms: int, n_features: int) -> float:
    """Expected number of terms that share a column with at least one other term.

    A given term avoids all n_terms - 1 others with probability (1 - 1/m)^(n_terms - 1).
    For the 488 distinct words of the reviews and 1,024 columns this is about 185:
    roughly 185 of the 488 words share a column with another word. Gain: no
    vocabulary to store or fit, constant memory, unseen words need no special
    case. Loss: collisions blur different words together, and a column can no
    longer be read back as a word.
    """
    m = n_features
    return n_terms * (1 - (1 - 1 / m) ** (n_terms - 1))


# Exercise 5 -------------------------------------------------------------------

def vetoed_documents(train_counts: np.ndarray, train_y, test_counts: np.ndarray) -> int:
    """Number of test documents for which every class gets log-likelihood -inf with alpha = 0.

    Such a document contains, for each class, at least one word never seen in that
    class. Unsmoothed naive Bayes cannot classify it at all (argmax of all -inf).
    """
    y = np.asarray(train_y)
    with np.errstate(divide="ignore"):
        log_theta = np.stack([np.log(train_counts[y == c].sum(0) / train_counts[y == c].sum())
                              for c in np.unique(y)])
    vetoed = 0
    for x in test_counts:
        used = x > 0
        if all(np.isneginf(row[used]).any() for row in log_theta):
            vetoed += 1
    return vetoed


def alpha_sweep(texts: list[str], labels: list[str], alphas, k: int = 5) -> dict[float, float]:
    """Mean k-fold accuracy (pairs kept together) of unigram-count naive Bayes per smoothing value.

    Accuracy falls for large alpha because a large alpha adds the same pseudo-count
    to every word in both classes, which pulls every theta_c,t towards the uniform
    1/V and shrinks the log-ratios that separate the classes. With very few counts
    per word, alpha = 5 drowns most of the evidence.
    """
    labels = np.asarray(labels)
    out = {}
    for a in alphas:
        accs = []
        for f in range(k):
            test = (np.arange(len(texts)) // 2) % k == f
            tr = [t for t, m in zip(texts, test) if not m]
            te = [t for t, m in zip(texts, test) if m]
            v = build_vocabulary(tr)
            nb = MultinomialNaiveBayes(alpha=a).fit(count_matrix(tr, v), labels[~test])
            accs.append((nb.predict(count_matrix(te, v)) == labels[test]).mean())
        out[a] = float(np.mean(accs))
    return out

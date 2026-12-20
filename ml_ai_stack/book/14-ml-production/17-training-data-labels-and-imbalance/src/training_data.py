"""Getting training data right: sampling (reservoir, stratified, and what convenience samples do),
programmatic labelling with labelling functions and a label model, active learning by uncertainty
sampling, and class imbalance (the accuracy trap, PR curves, class weights, resampling, threshold moving
and the prior correction after undersampling). Chapter 14.17."""
from __future__ import annotations

import random
import re
from collections import Counter

import numpy as np

ABSTAIN = -1


# ---------------------------------------------------------------- sampling
def reservoir_sample(stream, k: int, seed: int = 0) -> list:
    """Algorithm R: a uniform sample of k items from a stream of unknown length, in one pass and O(k)
    memory. Item i (0-based) replaces a random slot with probability k / (i + 1)."""
    rng = random.Random(seed)
    res = []
    for i, x in enumerate(stream):
        if i < k:
            res.append(x)
        else:
            j = rng.randint(0, i)
            if j < k:
                res[j] = x
    return res


def stratified_sample(groups: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Indices of a sample with each group represented in proportion to its size (at least one each)."""
    rng = np.random.default_rng(seed)
    out = []
    labels, counts = np.unique(groups, return_counts=True)
    for g, c in zip(labels, counts):
        idx = np.flatnonzero(groups == g)
        take = max(1, int(round(n * c / len(groups))))
        out.append(rng.choice(idx, size=min(take, len(idx)), replace=False))
    return np.concatenate(out)


# ---------------------------------------------------------------- weak supervision
POS_WORDS = ["great", "excellent", "love", "perfect", "amazing", "recommend", "happy", "best"]
NEG_WORDS = ["terrible", "awful", "broken", "refund", "worst", "disappointed", "waste", "returned"]
NEUTRAL = ["the", "it", "was", "this", "product", "arrived", "box", "after", "days", "and", "i", "my", "a",
           "for", "with", "price", "size", "color", "battery", "screen", "delivery", "seller", "really", "very"]


def make_reviews(n: int, seed: int = 0, pos_share: float = 0.5):
    """Synthetic product reviews with a hidden sentiment label. Sentiment words are noisy: a positive review
    sometimes contains a negative word ('not terrible at all'), some reviews have no sentiment word, and
    star-rating mentions are present only sometimes."""
    rng = random.Random(seed)
    texts, labels = [], []
    for _ in range(n):
        y = int(rng.random() < pos_share)
        words = [rng.choice(NEUTRAL) for _ in range(rng.randint(6, 14))]
        own, other = (POS_WORDS, NEG_WORDS) if y else (NEG_WORDS, POS_WORDS)
        for _ in range(rng.choice([0, 1, 1, 2, 3])):
            words.insert(rng.randrange(len(words) + 1), rng.choice(own))
        if rng.random() < 0.15:
            words.insert(rng.randrange(len(words) + 1), "not " + rng.choice(other))
        elif rng.random() < 0.1:
            words.insert(rng.randrange(len(words) + 1), rng.choice(other))
        if rng.random() < 0.3:
            stars = rng.choice([4, 5]) if y else rng.choice([1, 2])
            if rng.random() < 0.1:
                stars = rng.choice([1, 2, 4, 5])
            words.append(f"{stars} stars")
        if y and rng.random() < 0.2:
            words.append("!")
        texts.append(" ".join(words))
        labels.append(y)
    return texts, np.array(labels)


def _unnegated(t):
    toks = t.split()
    return {w for i, w in enumerate(toks) if i == 0 or toks[i - 1] != "not"}


def lf_positive_words(t):
    return 1 if _unnegated(t) & set(POS_WORDS) else ABSTAIN


def lf_negative_words(t):
    return 0 if _unnegated(t) & set(NEG_WORDS) else ABSTAIN


def lf_stars(t):
    m = re.search(r"(\d) stars", t)
    return ABSTAIN if not m else int(int(m.group(1)) >= 4)


def lf_exclamation(t):
    return 1 if "!" in t else ABSTAIN


def lf_refund(t):
    return 0 if {"refund", "returned"} & _unnegated(t) else ABSTAIN


def lf_negation(t):
    """'not terrible' reads positive, 'not great' reads negative."""
    m = re.search(r"not (\w+)", t)
    if not m:
        return ABSTAIN
    return 1 if m.group(1) in NEG_WORDS else 0 if m.group(1) in POS_WORDS else ABSTAIN


LFS = [lf_positive_words, lf_negative_words, lf_stars, lf_exclamation, lf_refund, lf_negation]


def apply_lfs(texts, lfs=LFS) -> np.ndarray:
    return np.array([[lf(t) for lf in lfs] for t in texts])


def lf_summary(L: np.ndarray, y: np.ndarray | None = None) -> list[dict]:
    """Coverage (share of examples where the LF votes), conflicts (votes against another LF) and, when gold
    labels are given, accuracy where it votes."""
    out = []
    for j in range(L.shape[1]):
        v = L[:, j] != ABSTAIN
        others = np.delete(L, j, axis=1)
        conflict = np.mean([v[i] and any(o != ABSTAIN and o != L[i, j] for o in others[i]) for i in range(len(L))])
        row = {"coverage": float(v.mean()), "conflict": float(conflict)}
        if y is not None:
            row["accuracy"] = float((L[v, j] == y[v]).mean()) if v.any() else float("nan")
        out.append(row)
    return out


def majority_vote(L: np.ndarray) -> np.ndarray:
    """Probability of class 1 from the votes; 0.5 where every LF abstains or votes tie."""
    pos = (L == 1).sum(1)
    neg = (L == 0).sum(1)
    return np.where(pos + neg == 0, 0.5, np.where(pos > neg, 1.0, np.where(neg > pos, 0.0, 0.5)))


def label_model(L: np.ndarray, iters: int = 50, smoothing: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """A Dawid-Skene label model (the idea behind Snorkel's): the true label y is hidden, and each LF j
    outputs abstain, 0 or 1 with class-conditional probabilities theta[j, y, output], LFs independent given
    y. That includes how often an LF fires for each class, which is what makes one-sided LFs informative.
    EM from a majority-vote start, no gold labels. Returns (P(y=1) per example, each LF's estimated accuracy
    when it votes)."""
    n, m = L.shape
    V = np.where(L == ABSTAIN, 0, L + 1)          # 0 abstain, 1 votes 0, 2 votes 1
    q = majority_vote(L)
    q = np.where(q == 0.5, 0.5, 0.25 + 0.5 * q)   # soften the start
    for _ in range(iters):
        post = np.stack([1 - q, q], 1)            # n x 2
        prior = post.mean(0)
        theta = np.zeros((m, 2, 3))
        for j in range(m):
            for v in range(3):
                theta[j, :, v] = post[V[:, j] == v].sum(0) + smoothing
            theta[j] /= theta[j].sum(1, keepdims=True)
        logp = np.log(prior)[None, :].repeat(n, 0)
        for j in range(m):
            logp += np.log(theta[j][:, V[:, j]].T)
        logp -= logp.max(1, keepdims=True)
        pr = np.exp(logp)
        q = pr[:, 1] / pr.sum(1)
    acc = np.array([(theta[j, 0, 1] * prior[0] + theta[j, 1, 2] * prior[1])
                    / (prior[0] * (1 - theta[j, 0, 0]) + prior[1] * (1 - theta[j, 1, 0])) for j in range(m)])
    return q, acc


def bow(texts, vocab=None):
    from sklearn.feature_extraction.text import CountVectorizer
    vec = CountVectorizer(token_pattern=r"[^ ]+", ngram_range=(1, 2), vocabulary=vocab, binary=True)
    return vec, (vec.fit_transform(texts) if vocab is None else vec.transform(texts))


def train_on_soft_labels(X, p, C: float = 1.0):
    """Logistic regression on probabilistic labels: duplicate each example as class 1 with weight p and
    class 0 with weight 1 - p (the noise-aware loss)."""
    from scipy.sparse import vstack
    from sklearn.linear_model import LogisticRegression
    keep = np.abs(p - 0.5) > 1e-9
    Xk, pk = X[keep], p[keep]
    X2 = vstack([Xk, Xk])
    y2 = np.r_[np.ones(Xk.shape[0]), np.zeros(Xk.shape[0])]
    w2 = np.r_[pk, 1 - pk]
    return LogisticRegression(C=C, max_iter=2000).fit(X2, y2, sample_weight=w2)


# ---------------------------------------------------------------- active learning
def active_learning(X_pool, y_pool, X_test, y_test, strategy: str = "uncertainty", start: int = 20,
                    batch: int = 10, rounds: int = 15, seed: int = 0):
    """Pool-based active learning with logistic regression: start from `start` random labels, then each
    round label the `batch` pool examples the current model is least sure about (uncertainty) or random
    ones. Returns [(n_labelled, test accuracy)]."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    labelled = list(rng.choice(len(y_pool), size=start, replace=False))
    curve = []
    for r in range(rounds + 1):
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(X_pool[labelled], y_pool[labelled])
        curve.append((len(labelled), float(clf.score(X_test, y_test))))
        if r == rounds:
            break
        rest = np.setdiff1d(np.arange(len(y_pool)), labelled)
        if strategy == "uncertainty":
            proba = clf.predict_proba(X_pool[rest])
            top2 = np.sort(proba, 1)[:, -2:]
            margin = top2[:, 1] - top2[:, 0]
            pick = rest[np.argsort(margin)[:batch]]
        else:
            pick = rng.choice(rest, size=batch, replace=False)
        labelled += list(pick)
    return curve


# ---------------------------------------------------------------- class imbalance
def make_fraud(n: int, pos_rate: float = 0.01, seed: int = 0, d: int = 10):
    """Transactions with a rare positive class that differs only moderately from the negatives."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < pos_rate).astype(int)
    X = rng.normal(size=(n, d))
    shift = np.zeros(d)
    shift[:4] = [1.2, -1.0, 0.8, 0.6]
    X[y == 1] += shift
    X[:, 4] += 0.5 * X[:, 0] * y      # an interaction that only matters for positives
    return X, y


def precision_recall_at(y, score, threshold):
    pred = score >= threshold
    tp = int((pred & (y == 1)).sum())
    return tp / max(int(pred.sum()), 1), tp / max(int((y == 1).sum()), 1)


def threshold_for_precision(y, score, target: float) -> float:
    """Lowest threshold whose precision on (validation) data reaches the target."""
    for t in np.sort(np.unique(score)):
        p, _ = precision_recall_at(y, score, t)
        if p >= target:
            return float(t)
    return float(score.max())


def prior_correction(p_sampled: np.ndarray, beta: float) -> np.ndarray:
    """Undo the effect of keeping only a share beta of negatives in training (Dal Pozzolo et al. 2015):
    p = beta p_s / (beta p_s - p_s + 1)."""
    return beta * p_sampled / (beta * p_sampled - p_sampled + 1)

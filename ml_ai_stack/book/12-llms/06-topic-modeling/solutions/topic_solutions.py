"""Solutions for chapter 12.6 exercises."""
from __future__ import annotations

import math

import numpy as np


def ctfidf_loops(counts) -> list[list[float]]:
    """Exercise 1. W[c][t] = counts[c][t] * log(1 + A / f_t), written with plain loops.

    For counts [[4, 1, 0], [0, 1, 6]]: f = (4, 2, 6) and A = (5 + 7) / 2 = 6, so the multipliers are
    log(1 + 6/4) = 0.916, log(1 + 6/2) = 1.386 and log(1 + 6/6) = 0.693. The third word has the largest total
    count f_t and therefore the smallest multiplier, even though it is concentrated in one cluster: c-TF-IDF
    penalises words that are frequent overall (large f_t), not words that are spread evenly. This is why very
    frequent words such as `the` still rank high if their raw counts are huge, but with a damped weight.
    """
    n_c, n_t = len(counts), len(counts[0])
    f = [sum(counts[c][t] for c in range(n_c)) for t in range(n_t)]
    A = sum(sum(row) for row in counts) / n_c
    return [[counts[c][t] * math.log(1 + A / f[t]) if f[t] else 0.0 for t in range(n_t)] for c in range(n_c)]


def gibbs_conditional(n_dk, n_kw, n_k, alpha: float, beta: float, V: int) -> np.ndarray:
    """Exercise 2. Probability of each topic for one token: proportional to
    (n_dk + alpha) * (n_kw + beta) / (n_k + V * beta), counts excluding the token itself.

    A topic with n_dk = 0 still has positive probability because of the alpha smoothing; without it a topic
    that a document does not use yet could never be chosen, and the sampler would get stuck in its initial
    assignment (the chain would not be ergodic).
    """
    w = (np.asarray(n_dk, float) + alpha) * (np.asarray(n_kw, float) + beta) / (np.asarray(n_k, float) + V * beta)
    return w / w.sum()


def train_perplexity(theta: np.ndarray, phi: np.ndarray, docs_ids: list[list[int]]) -> float:
    """Exercise 3. exp of the negative mean log-probability of the tokens under the mixture sum_k theta_dk phi_kw.

    Measured on the bundled corpus: Gibbs 47.2, scikit-learn 47.0, one-topic unigram 101.8. The two LDA fits are
    equal for practical purposes and both explain the data far better than a single word distribution. Lower
    training perplexity is not "better topics": it keeps falling as capacity grows and says nothing about
    whether the topics are readable.
    """
    total, n = 0.0, 0
    for d, doc in enumerate(docs_ids):
        p = theta[d] @ phi[:, doc]
        total += np.log(p).sum()
        n += len(doc)
    return float(np.exp(-total / n))


def unigram_perplexity(docs_ids: list[list[int]], V: int) -> float:
    counts = np.bincount([w for d in docs_ids for w in d], minlength=V) + 1e-12
    p = counts / counts.sum()
    n = sum(len(d) for d in docs_ids)
    return float(np.exp(-sum(np.log(p[w]) for d in docs_ids for w in d) / n))


def assign_outliers(Z: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 4. Give every noise point (-1) the label of the nearest cluster centroid.
    Returns (new labels, was_outlier flags).

    Measured with the MLM-encoder embeddings of step 5 (PCA to 5 dimensions, HDBSCAN with min_cluster_size 10): the
    ARI against the dominant topic is 0.51 with the noise label, 0.95 on the 71% of documents HDBSCAN did
    cluster, and 0.79 after reassigning the noise. HDBSCAN is accurate where it commits; the noise documents are
    mostly the mixed ones, and forcing them into one cluster costs accuracy. In production keep the flag, send
    flagged documents to a human or split them into smaller units, and do not report them as confident members.
    """
    labels = np.asarray(labels)
    ids = sorted(set(labels.tolist()) - {-1})
    centroids = np.stack([Z[labels == c].mean(0) for c in ids])
    noise = labels == -1
    new = labels.copy()
    if noise.any():
        d = ((Z[noise][:, None, :] - centroids[None]) ** 2).sum(-1)
        new[noise] = np.array(ids)[d.argmin(1)]
    return new, noise


def soft_topics(Z: np.ndarray, centroids: np.ndarray, tau: float) -> np.ndarray:
    """Exercise 5. Softmax of the negative distances to the centroids, temperature tau."""
    d = np.linalg.norm(Z[:, None, :] - centroids[None], axis=-1)
    s = -d / tau
    s -= s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def matched_mae(P: np.ndarray, theta: np.ndarray) -> float:
    """Mean absolute error between predicted proportions P (D x K) and true proportions after the best
    one-to-one matching of columns (Hungarian algorithm on the overlap P^T theta)."""
    from scipy.optimize import linear_sum_assignment
    overlap = P.T @ theta
    r, c = linear_sum_assignment(-overlap)
    order = np.empty(P.shape[1], dtype=int)
    order[c] = r                                  # true topic t is predicted column order[t]
    return float(np.abs(P[:, order] - theta).mean())


def best_tau(Z, centroids, theta, taus=(0.01, 0.03, 0.1, 0.3, 1.0)) -> tuple[float, float]:
    """Exercise 5. (tau, error) with the smallest matched error.

    Measured on the bundled corpus the best tau is 0.3 with mean absolute error 0.09, while LDA's
    document-topic output has 0.015. Hard clusters plus a softmax over distances can express "this document is
    between food and sport", but only through geometry that was never trained to represent proportions;
    LDA estimates proportions directly from the words.
    """
    errs = [(matched_mae(soft_topics(Z, centroids, t), theta), t) for t in taus]
    e, tau = min(errs)
    return tau, e

"""Neural multilabel classification, thresholds, co-occurrence, votes and label hierarchies (chapter 15.20)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from mlpat_reframing import mlp

LABELS = ["sports", "politics", "economy", "health", "science", "election"]


def make_tagging(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic articles with 12 numeric features and six tags.

    Each tag has its own linear score. "election" almost never appears alone: it is only drawn when
    "politics" is on. Base rates differ a lot, so one global threshold cannot suit every tag.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 12))
    w = np.random.default_rng(7).normal(size=(12, 6)) * 0.9
    bias = np.array([-0.4, -1.0, -1.8, -2.4, -3.0, -3.0])
    p = 1 / (1 + np.exp(-(x @ w + bias)))
    y = (rng.random(p.shape) < p).astype(float)
    y[:, 5] = y[:, 5] * y[:, 1]
    return x, y


def fit_multilabel(x: np.ndarray, y: np.ndarray, epochs: int = 300, seed: int = 0, hidden: int = 48) -> nn.Module:
    """One logit per label; BCEWithLogitsLoss treats each label as its own yes/no problem."""
    torch.manual_seed(seed)
    net = mlp(x.shape[1], y.shape[1], hidden)
    opt = torch.optim.Adam(net.parameters(), 1e-2, weight_decay=1e-3)
    X, Y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss_fn(net(X), Y).backward()
        opt.step()
    return net


def predict_label_probs(net: nn.Module, x: np.ndarray) -> np.ndarray:
    """Independent sigmoid per label. The rows do NOT sum to 1."""
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(x, dtype=torch.float32))).numpy()


def f1_per_label(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    tp = (y * pred).sum(0)
    return 2 * tp / np.maximum(y.sum(0) + pred.sum(0), 1)


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_per_label(y, pred).mean())


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold on one label's scores that maximises F1 (searched over the observed scores)."""
    best, best_t = -1.0, 0.5
    for t in np.unique(p):
        pred = (p >= t).astype(float)
        f = 2 * (y * pred).sum() / max(y.sum() + pred.sum(), 1)
        if f > best:
            best, best_t = f, float(t)
    return best_t


def per_label_thresholds(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.array([best_f1_threshold(y[:, j], p[:, j]) for j in range(y.shape[1])])


def frequency_thresholds(y_train: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-label threshold at which the share of predicted positives equals the label's training frequency."""
    rate = y_train.mean(0)
    return np.array([np.quantile(p[:, j], 1 - rate[j]) for j in range(p.shape[1])])


def top_k_predictions(p: np.ndarray, k: int) -> np.ndarray:
    """Switch on the k highest-scoring labels in every row."""
    out = np.zeros_like(p)
    idx = np.argsort(-p, axis=1)[:, :k]
    np.put_along_axis(out, idx, 1.0, axis=1)
    return out


def cooccurrence(y: np.ndarray) -> np.ndarray:
    """C[i, j] = number of rows where labels i and j are both on (the diagonal counts each label)."""
    return y.T @ y


def conditional_cooccurrence(y: np.ndarray) -> np.ndarray:
    """P[i, j] = P(label j on | label i on), from the co-occurrence counts."""
    c = cooccurrence(y)
    return c / np.maximum(np.diag(c)[:, None], 1)


def alone_fraction(y: np.ndarray) -> np.ndarray:
    """For each label, the fraction of its positive rows in which no other label is on."""
    n_on = y.sum(1)
    return np.array([np.mean(n_on[y[:, j] == 1] == 1) for j in range(y.shape[1])])


def vote_tags(votes: np.ndarray, k: int) -> np.ndarray:
    """Aggregate raters' votes. votes[r, t] = 1 when rater r applied tag t; keep tags with at least k votes."""
    return (votes.sum(0) >= k).astype(int)


def make_hierarchy(n: int, seed: int = 0, n_coarse: int = 4, n_fine: int = 3):
    """Fine classes live in coarse groups. Coarse groups differ in the first 2 features, fine classes
    inside a group in the next 2 (smaller shifts), the other 6 features are noise."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(n_coarse, size=n)
    fine_in = rng.integers(n_fine, size=n)
    centres_c = np.random.default_rng(11).normal(size=(n_coarse, 2)) * 2.0
    centres_f = np.random.default_rng(12).normal(size=(n_coarse, n_fine, 2)) * 0.9
    x = rng.normal(size=(n, 10))
    x[:, :2] += centres_c[coarse]
    x[:, 2:4] += centres_f[coarse, fine_in]
    return x, coarse, coarse * n_fine + fine_in

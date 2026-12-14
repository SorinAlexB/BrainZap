"""Softmax regression trained three ways: plain SGD, DP-SGD (Abadi et al. 2016)
and federated averaging (McMahan et al. 2017), plus a loss-threshold
membership-inference attack. NumPy only."""
from __future__ import annotations

import numpy as np


def add_bias(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, np.ones((len(X), 1))])


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    return (X @ W.T).argmax(axis=1)


def accuracy(W: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    return float((predict(W, X) == y).mean())


def example_losses(W: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cross-entropy loss of each example (W has shape (classes, features))."""
    p = softmax(X @ W.T)
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-300, None))


def per_example_grads(W: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gradient of each example's loss, shape (n, classes, features):
    (softmax(x W^T) - onehot(y)) outer x."""
    P = softmax(X @ W.T)
    P[np.arange(len(y)), y] -= 1.0
    return P[:, :, None] * X[:, None, :]


def clip_rows(G: np.ndarray, clip: float) -> np.ndarray:
    """Scale each per-example gradient so its L2 norm is at most `clip`."""
    norms = np.sqrt((G ** 2).sum(axis=(1, 2)))
    scale = np.minimum(1.0, clip / np.maximum(norms, 1e-12))
    return G * scale[:, None, None]


def train_sgd(X, y, n_classes, epochs, lr, batch, rng, l2=0.0) -> np.ndarray:
    """Plain minibatch SGD on mean cross-entropy (+ l2/2 * |W|^2)."""
    W = np.zeros((n_classes, X.shape[1]))
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            g = per_example_grads(W, X[idx], y[idx]).mean(axis=0) + l2 * W
            W -= lr * g
    return W


def train_dpsgd(X, y, n_classes, steps, lr, lot_size, clip, sigma, rng) -> np.ndarray:
    """DP-SGD. Each step: Poisson-sample a lot (each example joins with
    probability q = lot_size / n), clip each per-example gradient to norm `clip`,
    sum them, add N(0, (sigma * clip)^2) to every coordinate, divide by the
    expected lot size, and take a gradient step."""
    n = len(X)
    q = lot_size / n
    W = np.zeros((n_classes, X.shape[1]))
    for _ in range(steps):
        idx = np.flatnonzero(rng.random(n) < q)
        if len(idx):
            total = clip_rows(per_example_grads(W, X[idx], y[idx]), clip).sum(axis=0)
        else:
            total = np.zeros_like(W)
        total = total + rng.normal(0.0, sigma * clip, size=W.shape)
        W -= lr * total / lot_size
    return W


# --- Membership inference ---------------------------------------------------

def auc_from_scores(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie), computed from ranks."""
    scores = np.concatenate([pos, neg])
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    # average ranks for ties
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def membership_auc(W, X_members, y_members, X_non, y_non) -> float:
    """Loss-threshold attack: guess 'member' when the loss is small.
    Returns the AUC of the score -loss (0.5 means no leakage)."""
    return auc_from_scores(-example_losses(W, X_members, y_members),
                           -example_losses(W, X_non, y_non))


def membership_advantage(W, X_members, y_members, X_non, y_non) -> float:
    """max over thresholds of TPR - FPR for the loss-threshold attack."""
    lm = example_losses(W, X_members, y_members)
    ln = example_losses(W, X_non, y_non)
    best = 0.0
    for t in np.unique(np.concatenate([lm, ln])):
        best = max(best, float((lm <= t).mean() - (ln <= t).mean()))
    return best


# --- Federated averaging ------------------------------------------------------

def partition_iid(n: int, n_clients: int, rng) -> list[np.ndarray]:
    return [np.sort(p) for p in np.array_split(rng.permutation(n), n_clients)]


def partition_label_skew(y: np.ndarray, n_clients: int, shards_per_client: int,
                         rng) -> list[np.ndarray]:
    """McMahan et al.'s 'pathological non-IID' split: sort by label, cut into
    n_clients * shards_per_client shards, give each client random shards."""
    order = np.argsort(y, kind="stable")
    shards = np.array_split(order, n_clients * shards_per_client)
    pick = rng.permutation(len(shards))
    return [np.sort(np.concatenate([shards[s] for s in
            pick[c * shards_per_client:(c + 1) * shards_per_client]]))
            for c in range(n_clients)]


def local_update(W, X, y, epochs, lr, batch, rng) -> np.ndarray:
    """ClientUpdate: `epochs` passes of minibatch SGD starting from W.
    batch=None means one full-batch step per epoch."""
    W = W.copy()
    n = len(X)
    b = n if batch is None else batch
    for _ in range(epochs):
        order = rng.permutation(n)
        for i in range(0, n, b):
            idx = order[i:i + b]
            W -= lr * per_example_grads(W, X[idx], y[idx]).mean(axis=0)
    return W


def fedavg(X, y, parts, n_classes, rounds, epochs, lr, batch, frac, rng,
           eval_fn=None):
    """FederatedAveraging. Every round the server samples max(1, round(frac * K))
    clients, each runs local_update from the global weights, and the server sets
    the new global weights to the average of the results weighted by n_k.
    Returns (W, history) where history[r] = eval_fn(W) after round r."""
    W = np.zeros((n_classes, X.shape[1]))
    K = len(parts)
    m = max(1, round(frac * K))
    history = []
    for _ in range(rounds):
        chosen = rng.choice(K, size=m, replace=False)
        sizes = np.array([len(parts[k]) for k in chosen], dtype=float)
        updates = [local_update(W, X[parts[k]], y[parts[k]], epochs, lr, batch, rng)
                   for k in chosen]
        W = sum(w * u for w, u in zip(sizes / sizes.sum(), updates))
        if eval_fn is not None:
            history.append(eval_fn(W))
    return W, history

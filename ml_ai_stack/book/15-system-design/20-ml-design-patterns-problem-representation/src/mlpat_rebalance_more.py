"""Rebalancing extras: bias initialisation, balanced bagging, reweighting, minority floor, anomaly scores (chapter 15.20)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.base import clone
from sklearn.cluster import KMeans
from torch import nn


def prior_entropy(p: float) -> float:
    """Binary entropy in nats: -(p log p + (1 - p) log(1 - p)). The loss of a model that always says p."""
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def make_rare_binary(n: int, rate: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """6 features; the positive class is shifted by 1.2 along a fixed direction (a hard problem at low rate)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(float)
    direction = np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.0])
    x = rng.normal(size=(n, 6)) + 1.2 * y[:, None] * direction
    return x, y


def initial_and_early_loss(x: np.ndarray, y: np.ndarray, bias_init: bool, steps: int = 50, seed: int = 0) -> tuple[float, float]:
    """Loss before any update and mean loss over the first `steps` full-batch steps.

    The last layer's weights start at zero in both cases, so the first prediction is a constant:
    sigmoid(bias). bias_init=True sets the bias to log(p / (1 - p)) with p the training rate.
    """
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.ReLU(), nn.Linear(16, 1))
    nn.init.zeros_(net[2].weight)
    nn.init.constant_(net[2].bias, float(np.log(y.mean() / (1 - y.mean()))) if bias_init else 0.0)
    X, Y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)[:, None]
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.SGD(net.parameters(), lr=0.05)
    first, losses = None, []
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(net(X), Y)
        first = float(loss.detach()) if first is None else first
        losses.append(float(loss.detach()))
        loss.backward()
        opt.step()
    return first, float(np.mean(losses))


def balanced_bagging_scores(model, x: np.ndarray, y: np.ndarray, x_test: np.ndarray, k: int = 10, seed: int = 0,
                            combine: str = "mean") -> np.ndarray:
    """k copies of `model`, each fitted on ALL minority rows and a different random slice of the majority
    of the same size; scores are combined by mean or median."""
    rng = np.random.default_rng(seed + 10_000)      # offset: reusing the data's own seed would correlate the draws
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    scores = []
    for _ in range(k):
        idx = np.concatenate([pos, rng.choice(neg, len(pos), replace=False)])
        scores.append(clone(model).fit(x[idx], y[idx]).predict_proba(x_test)[:, 1])
    s = np.array(scores)
    return s.mean(0) if combine == "mean" else np.median(s, axis=0)


def downsample_with_weights(x: np.ndarray, y: np.ndarray, majority_keep: float, seed: int = 0):
    """Keep a random `majority_keep` share of the majority rows; give each kept one the weight 1 / majority_keep,
    so that the weighted class ratio equals the original one."""
    rng = np.random.default_rng(seed + 10_000)      # offset: reusing the data's own seed would correlate the draws
    keep = (y == 1) | (rng.random(len(y)) < majority_keep)
    w = np.where(y[keep] == 1, 1.0, 1.0 / majority_keep)
    return x[keep], y[keep], w


def fit_ar1(history: np.ndarray) -> tuple[float, float]:
    """Least-squares phi in x_t = phi x_{t-1} + e_t, and the standard deviation of the residuals e."""
    a, b = history[:-1], history[1:]
    phi = float(a @ b / (a @ a))
    return phi, float((b - phi * a).std())


def ar1_residual_flags(series: np.ndarray, phi: float, sigma: float, k: float = 4.0) -> np.ndarray:
    """Flag t when the one-step forecast phi * x_{t-1} misses x_t by more than k sigma. The first point is never flagged."""
    resid = series[1:] - phi * series[:-1]
    flags = np.zeros(len(series), dtype=bool)
    flags[1:] = np.abs(resid) > k * sigma
    return flags


def kmeans_distance_scores(x_train: np.ndarray, x_test: np.ndarray, k: int = 3, seed: int = 0) -> np.ndarray:
    """Anomaly score: distance to the nearest of k centroids learned on (mostly normal) training rows."""
    km = KMeans(k, n_init=5, random_state=seed).fit(x_train)
    return km.transform(x_test).min(axis=1)

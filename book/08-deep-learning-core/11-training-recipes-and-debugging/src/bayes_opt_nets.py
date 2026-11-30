"""Bayesian optimization of network hyperparameters with median-stopping pruning (chapter 8.11).

A Gaussian-process surrogate (squared-exponential kernel, fixed hyperparameters on inputs scaled to
the unit cube, from chapter 7.7), the expected-improvement acquisition, and a median pruner that
stops a trial whose intermediate score is worse than the median of finished trials at the same epoch.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.stats import norm

Array = np.ndarray


# ---------------------------------------------------------------- GP surrogate and acquisition

def rbf(A: Array, B: Array, ell: float = 0.3, sf2: float = 1.0) -> Array:
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return sf2 * np.exp(-0.5 * d2 / ell ** 2)


def gp_posterior(X: Array, y: Array, Xs: Array, ell: float = 0.3, sf2: float = 1.0, noise: float = 1e-4):
    """Posterior mean and standard deviation at Xs of a zero-mean GP fitted to (X, y), by Cholesky."""
    K = rbf(X, X, ell, sf2) + noise * np.eye(len(X))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    Ks = rbf(X, Xs, ell, sf2)
    mu = Ks.T @ alpha
    v = np.linalg.solve(L, Ks)
    var = np.maximum(sf2 - (v ** 2).sum(0), 1e-12)
    return mu, np.sqrt(var)


def expected_improvement(mu: Array, sigma: Array, best: float, xi: float = 0.0) -> Array:
    """EI for maximization: E[max(f - best - xi, 0)] with f ~ N(mu, sigma^2)
    = (mu - best - xi) Phi(z) + sigma phi(z), z = (mu - best - xi) / sigma."""
    imp = mu - best - xi
    z = imp / np.maximum(sigma, 1e-12)
    return np.where(sigma > 1e-12, imp * norm.cdf(z) + sigma * norm.pdf(z), np.maximum(imp, 0.0))


# ---------------------------------------------------------------- the search space

# (low, high, scale): learning rate on a log scale, width on a log scale (rounded), dropout linear
SPACE = {"lr": (1e-4, 0.3, "log"), "width": (8, 256, "log"), "dropout": (0.0, 0.6, "linear")}


def decode(u: Array) -> dict:
    """Map a point of the unit cube to hyperparameters."""
    out = {}
    for ui, (name, (lo, hi, scale)) in zip(u, SPACE.items()):
        v = math.exp(math.log(lo) + ui * (math.log(hi) - math.log(lo))) if scale == "log" else lo + ui * (hi - lo)
        out[name] = int(round(v)) if name == "width" else float(v)
    return out


# ---------------------------------------------------------------- pruning

class MedianPruner:
    """Stop a trial at epoch e when its score is below the median of the scores that finished trials
    had at epoch e. Nothing is pruned until `n_startup` trials have finished or before `warmup` epochs."""

    def __init__(self, n_startup: int = 5, warmup: int = 5):
        self.n_startup, self.warmup = n_startup, warmup
        self.finished: list[dict[int, float]] = []

    def should_prune(self, epoch: int, score: float) -> bool:
        if len(self.finished) < self.n_startup or epoch < self.warmup:
            return False
        others = [h[epoch] for h in self.finished if epoch in h]
        return len(others) >= self.n_startup and score < float(np.median(others))

    def finish(self, history: dict[int, float]) -> None:
        self.finished.append(history)


# ---------------------------------------------------------------- the objective: a small MLP on digits

def train_trial(params: dict, seed: int = 0, epochs: int = 30, report_every: int = 5,
                pruner: MedianPruner | None = None, data=None):
    """Train a 64-width-width-10 MLP; return (final validation accuracy, {epoch: score}, epochs actually run).

    The score at each report is the best validation accuracy so far. If a pruner is given and says stop,
    training ends and the best-so-far score is the trial's value.
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    from training_recipes import digits_tensors, evaluate

    Xtr, ytr, Xva, yva = data if data is not None else digits_tensors(600)
    w = params["width"]
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, w), nn.ReLU(), nn.Dropout(params["dropout"]),
                        nn.Linear(w, w), nn.ReLU(), nn.Dropout(params["dropout"]), nn.Linear(w, 10))
    opt = torch.optim.Adam(net.parameters(), lr=params["lr"])
    g = torch.Generator().manual_seed(seed)
    best, history, ran = 0.0, {}, 0
    for e in range(1, epochs + 1):
        net.train()
        for idx in torch.randperm(len(ytr), generator=g).split(64):
            opt.zero_grad()
            F.cross_entropy(net(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        ran = e
        if e % report_every == 0:
            acc = evaluate(net, Xva, yva)[1]
            best = max(best, acc) if np.isfinite(acc) else best
            history[e] = best
            if pruner is not None and pruner.should_prune(e, best):
                break
    return best, history, ran


# ---------------------------------------------------------------- the search loops

@dataclass
class SearchResult:
    values: list[float] = field(default_factory=list)
    epochs: list[int] = field(default_factory=list)
    params: list[dict] = field(default_factory=list)
    seconds: float = 0.0

    def best_so_far(self) -> np.ndarray:
        return np.maximum.accumulate(self.values)


def run_search(method: str, n_trials: int = 25, seed: int = 0, prune: bool = False, n_init: int = 6,
               n_candidates: int = 2000, objective: Callable | None = None) -> SearchResult:
    """method "random" or "bayes" (random for the first n_init trials, then maximize EI over random candidates).

    `objective(params, seed, pruner)` returns (value, history, epochs_run); the default is `train_trial`.
    With prune=True a MedianPruner is passed to the objective.
    """
    objective = objective or (lambda p, s, pr: train_trial(p, s, pruner=pr))
    rng = np.random.default_rng(seed)
    pruner = MedianPruner() if prune else None
    res = SearchResult()
    U: list[Array] = []
    t0 = time.perf_counter()
    for k in range(n_trials):
        if method == "random" or k < n_init:
            u = rng.random(len(SPACE))
        else:
            y = np.array(res.values)
            ys = (y - y.mean()) / (y.std() + 1e-9)
            cand = rng.random((n_candidates, len(SPACE)))
            mu, sd = gp_posterior(np.array(U), ys, cand)
            u = cand[np.argmax(expected_improvement(mu, sd, ys.max()))]
        U.append(u)
        params = decode(u)
        value, hist, ran = objective(params, seed * 1000 + k, pruner)
        if pruner is not None:
            pruner.finish(hist)
        res.values.append(value)
        res.epochs.append(ran)
        res.params.append(params)
    res.seconds = time.perf_counter() - t0
    return res

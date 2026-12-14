"""Solutions to the exercises of chapter 8.10 (regularization for deep nets)."""
from __future__ import annotations

import numpy as np

from regularization_deepnets import dropout_forward, smoothed_cross_entropy


def dropout_moments(x: float, p: float, n_samples: int = 400_000, seed: int = 0):
    """Empirical (mean, variance) of inverted dropout applied to the scalar x, and the theory (x, x^2 p / (1-p)).

    Written answer: the output is x/(1-p) with probability 1-p and 0 otherwise, so
    E = x, E[out^2] = x^2/(1-p), Var = x^2/(1-p) - x^2 = x^2 p/(1-p).
    The variance grows without bound as p -> 1, which is why large p is noisy.
    """
    rng = np.random.default_rng(seed)
    out, _ = dropout_forward(np.full(n_samples, float(x)), p, rng)
    return (float(out.mean()), float(out.var())), (x, x * x * p / (1 - p))


def sgd_l2_vs_decay_gap(steps: int = 50, lr: float = 0.1, lam: float = 0.5, seed: int = 0) -> float:
    """Max |difference| between SGD on loss + (lam/2)|w|^2 and SGD with decoupled decay w <- (1 - lr lam) w - lr g.

    The quadratic data loss is 0.5 w^T A w - b^T w. The two are algebraically identical
    for plain SGD, so the gap is rounding error.
    """
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(5, 5)); A = M @ M.T / 5 + np.eye(5); b = rng.normal(size=5)
    w1 = w2 = rng.normal(size=5)
    w1, w2 = w1.copy(), w2.copy()
    gap = 0.0
    for _ in range(steps):
        w1 = w1 - lr * (A @ w1 - b + lam * w1)           # L2 inside the gradient
        w2 = (1 - lr * lam) * w2 - lr * (A @ w2 - b)     # decoupled decay
        gap = max(gap, float(np.abs(w1 - w2).max()))
    return gap


def adam_l2_vs_decay_gap(steps: int = 50, lr: float = 0.05, wd: float = 0.5, seed: int = 0) -> float:
    """Max |difference| between torch Adam(weight_decay=wd) and AdamW(weight_decay=wd) on the same quadratic.

    Unlike SGD they differ, because Adam divides the L2 term by the running gradient scale.
    """
    import torch
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(5, 5)); A = torch.tensor(M @ M.T / 5 + np.eye(5)); b = torch.tensor(rng.normal(size=5))
    w0 = torch.tensor(rng.normal(size=5))
    ws = [w0.clone().requires_grad_(True) for _ in range(2)]
    opts = [torch.optim.Adam([ws[0]], lr=lr, weight_decay=wd), torch.optim.AdamW([ws[1]], lr=lr, weight_decay=wd)]
    for _ in range(steps):
        for w, opt in zip(ws, opts):
            opt.zero_grad()
            (0.5 * w @ A @ w - b @ w).backward()
            opt.step()
    return float((ws[0] - ws[1]).detach().abs().max())


def optimal_margin(k: int, eps: float) -> float:
    """Logit margin z_true - z_other (other logits equal) that minimizes the smoothed cross-entropy.

    The loss is minimized when the softmax equals the target: p_true = 1 - eps + eps/k,
    p_other = eps/k, so the margin is ln(p_true / p_other) = ln((k - (k-1) eps) / eps).
    With eps = 0 the margin is infinite.
    """
    if eps <= 0:
        return float("inf")
    return float(np.log((k - (k - 1) * eps) / eps))


def numeric_optimal_margin(k: int, eps: float) -> float:
    """The same margin found by a grid search over smoothed_cross_entropy, to check optimal_margin."""
    margins = np.linspace(0.0, 15.0, 30_001)
    losses = []
    for m in margins:
        z = np.zeros((1, k)); z[0, 0] = m
        losses.append(smoothed_cross_entropy(z, np.array([0]), eps)[0])
    return float(margins[int(np.argmin(losses))])

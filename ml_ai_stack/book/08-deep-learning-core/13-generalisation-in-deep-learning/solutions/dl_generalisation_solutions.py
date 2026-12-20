"""Reference solutions for the chapter 8.13 exercises."""
from __future__ import annotations

import torch
from torch import nn

from dl_generalisation import acc, apply_masks, magnitude_masks, net, train


def early_stopping_epoch(history, key: str = "val") -> int:
    """The epoch with the best validation accuracy in a train() history (first one on ties)."""
    return max(history, key=lambda h: (h[1][key], -h[0]))[0]


def gd_logistic_direction(X: torch.Tensor, y: torch.Tensor, lr: float = 0.5, steps: int = 20000) -> torch.Tensor:
    """Gradient descent on logistic loss (labels ±1, no bias) for separable data; returns the normalised
    weight direction, which converges to the maximum-margin (hard-margin SVM) direction."""
    w = torch.zeros(X.shape[1], dtype=X.dtype)
    for _ in range(steps):
        m = y * (X @ w)
        grad = -(X * (y * torch.sigmoid(-m)).unsqueeze(1)).mean(0)
        w -= lr * grad
    return w / w.norm()


def ridge_curve(F_tr: torch.Tensor, Y_tr: torch.Tensor, lam: float) -> torch.Tensor:
    """Ridge solution (F^T F + lam I)^-1 F^T Y; with a small lam it removes the peak at the interpolation
    threshold."""
    p = F_tr.shape[1]
    return torch.linalg.solve(F_tr.T @ F_tr + lam * torch.eye(p, dtype=F_tr.dtype), F_tr.T @ Y_tr)


def iterative_pruning(X, y, Xte, yte, rounds: int = 3, per_round: float = 0.5, epochs: int = 15, seed: int = 0):
    """Iterative magnitude pruning with rewinding to init: each round prunes per_round of the remaining
    weights. Returns [(sparsity, test accuracy)]."""
    model = net(256, seed=seed)
    init = {k: v.clone() for k, v in model.state_dict().items()}
    masks = None
    out = []
    keep = 1.0
    for r in range(rounds + 1):
        train(model, X, y, epochs=epochs, seed=seed, masks=masks)
        out.append((round(1 - keep, 4), acc(model, Xte, yte)))
        if r == rounds:
            break
        keep *= 1 - per_round
        masks = magnitude_masks(model, 1 - keep)
        model.load_state_dict(init)
        apply_masks(model, masks)
    return out

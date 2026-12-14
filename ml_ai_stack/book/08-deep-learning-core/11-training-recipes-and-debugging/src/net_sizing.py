"""Sizing a network (chapter 8.11): parameter counts, equal-budget depth versus width,
oversize-and-regularize, and pyramid versus constant widths."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def mlp_param_count(sizes: Sequence[int]) -> int:
    """Weights plus biases of a fully connected net with layer sizes [n_in, h1, ..., n_out]."""
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def width_for_budget(n_in: int, n_out: int, depth: int, budget: int) -> int:
    """The widest constant hidden width h with `depth` hidden layers whose parameter count is <= budget."""
    h = 1
    while mlp_param_count([n_in] + [h + 1] * depth + [n_out]) <= budget:
        h += 1
    return h


def make_net(sizes: Sequence[int], seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


def teacher_data(seed: int = 0, d: int = 6, depth: int = 5, width: int = 6, n_train: int = 2000, n_test: int = 1000):
    """Regression data from a random deep, narrow ReLU "teacher": a hierarchical target in which each layer
    builds on the features of the one before. Targets are standardized; inputs are N(0, I)."""
    teacher = make_net([d] + [width] * depth + [1], seed=100 + seed)
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n_train + n_test, d, generator=g)
    with torch.no_grad():
        y = teacher(X).squeeze(1)
    y = (y - y.mean()) / y.std()
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def train_regressor(net: nn.Module, X, y, Xte, yte, epochs: int = 300, lr: float = 3e-3, batch_size: int = 100,
                    seed: int = 0) -> float:
    """Adam on mean squared error; returns the test MSE."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(epochs):
        for idx in torch.randperm(len(y)).split(batch_size):
            opt.zero_grad()
            F.mse_loss(net(X[idx]).squeeze(1), y[idx]).backward()
            opt.step()
    with torch.no_grad():
        return F.mse_loss(net(Xte).squeeze(1), yte).item()


def train_classifier(net: nn.Module, X, y, Xte, yte, epochs: int = 300, lr: float = 3e-3, weight_decay: float = 0.0,
                     batch_size: int = 32, seed: int = 0, Xval=None, yval=None, patience: int | None = None):
    """Adam training; returns (train accuracy, test accuracy, epochs run). With Xval and patience, stop
    after `patience` epochs without a better validation loss and restore the best weights."""
    import copy

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, ran = float("inf"), None, 0, 0
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(y), generator=g).split(batch_size):
            opt.zero_grad()
            F.cross_entropy(net(X[idx]), y[idx]).backward()
            opt.step()
        ran += 1
        if patience is not None:
            net.eval()
            with torch.no_grad():
                v = F.cross_entropy(net(Xval), yval).item()
            if v < best - 1e-6:
                best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return ((net(X).argmax(1) == y).float().mean().item(), (net(Xte).argmax(1) == yte).float().mean().item(), ran)

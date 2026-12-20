"""Generalisation in deep learning, measured: memorising random labels, training through label noise and
early stopping, the implicit bias of gradient descent toward minimum-norm solutions, double descent in
the number of parameters, and lottery tickets found by magnitude pruning with rewinding. Chapter 8.13."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


def digits(seed: int = 0, n_train: int = 1000):
    """The 8x8 handwritten digits bundled with scikit-learn (1,797 images), scaled to [0, 1] and split."""
    from sklearn.datasets import load_digits
    d = load_digits()
    X = torch.tensor(d.data / 16.0, dtype=torch.float32)
    y = torch.tensor(d.target)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    X, y = X[perm], y[perm]
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def corrupt_labels(y: torch.Tensor, share: float, n_classes: int = 10, seed: int = 0):
    """Replace a share of labels by uniformly random wrong classes. Returns (noisy labels, mask of changed)."""
    g = torch.Generator().manual_seed(seed)
    flip = torch.rand(len(y), generator=g) < share
    shift = torch.randint(1, n_classes, (len(y),), generator=g)
    return torch.where(flip, (y + shift) % n_classes, y), flip


def net(width: int = 256, depth: int = 2, d_in: int = 64, n_out: int = 10, seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, n_out))


@torch.no_grad()
def acc(model, X, y) -> float:
    return float((model(X).argmax(1) == y).float().mean())


def train(model, X, y, epochs: int = 100, lr: float = 1e-3, batch: int = 64, seed: int = 0, eval_sets=None,
          every: int = 10, masks=None):
    """Adam on cross-entropy. eval_sets maps a name to (X, y); every `every` epochs their accuracies are
    recorded. masks (from pruning) are re-applied after every step. Returns the history."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr)
    hist = []
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if masks is not None:
                apply_masks(model, masks)
        if eval_sets and (ep % every == 0 or ep == epochs):
            hist.append((ep, {k: acc(model, a, b) for k, (a, b) in eval_sets.items()}))
    return hist


# ---------------------------------------------------------------- implicit bias
def gd_least_squares(A: torch.Tensor, b: torch.Tensor, lr: float = 0.01, steps: int = 20000, w0=None):
    """Plain gradient descent on ||A w - b||^2 / 2n from w0 (zeros by default)."""
    w = torch.zeros(A.shape[1], dtype=A.dtype) if w0 is None else w0.clone()
    n = len(b)
    for _ in range(steps):
        w -= lr * A.T @ (A @ w - b) / n
    return w


# ---------------------------------------------------------------- double descent
def random_relu_features(X: torch.Tensor, n_features: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(X.shape[1], n_features, generator=g, dtype=torch.float64) / X.shape[1] ** 0.5
    return torch.relu(X.double() @ W)


def min_norm_fit(F: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Least squares when there are fewer features than samples, and the minimum-norm interpolating
    solution when there are more: exactly what gradient descent from zero converges to."""
    return torch.linalg.pinv(F) @ Y


def double_descent_curve(Xtr, ytr, Xte, yte, sizes, seed: int = 0):
    """Test error of random-features regression on one-hot targets as the number of features grows."""
    Ytr = nn.functional.one_hot(ytr, 10).double()
    out = []
    for p in sizes:
        Ftr, Fte = random_relu_features(Xtr, p, seed), random_relu_features(Xte, p, seed)
        W = min_norm_fit(Ftr, Ytr)
        out.append((p, float(((Fte @ W).argmax(1) != yte).double().mean()),
                    float(((Ftr @ W).argmax(1) != ytr).double().mean()), float(W.norm())))
    return out


# ---------------------------------------------------------------- lottery tickets
def magnitude_masks(model: nn.Module, sparsity: float) -> dict:
    """Global magnitude pruning of weight matrices: keep the largest (1 - sparsity) share of weights across
    all Linear layers. Biases are kept."""
    ws = {n: p for n, p in model.named_parameters() if p.dim() == 2}
    allw = torch.cat([p.detach().abs().reshape(-1) for p in ws.values()])
    k = int(sparsity * len(allw))
    thresh = allw.kthvalue(k).values if k > 0 else torch.tensor(-1.0)
    return {n: (p.detach().abs() > thresh).float() for n, p in ws.items()}


@torch.no_grad()
def apply_masks(model: nn.Module, masks: dict):
    for n, p in model.named_parameters():
        if n in masks:
            p.mul_(masks[n])


def lottery_ticket(X, y, Xte, yte, sparsity: float, epochs: int = 30, rewind_epochs: int = 1, width: int = 256,
                   seed: int = 0):
    """Train dense; prune by magnitude; then retrain the sparse network from (a) the weights it had after
    `rewind_epochs` epochs (the 'ticket') and (b) a fresh random init with the same mask. Returns test
    accuracies (dense, ticket, random reinit)."""
    model = net(width, seed=seed)
    train(model, X, y, epochs=rewind_epochs, seed=seed)
    early = copy.deepcopy(model.state_dict())
    train(model, X, y, epochs=epochs - rewind_epochs, seed=seed + 1)
    dense = acc(model, Xte, yte)
    masks = magnitude_masks(model, sparsity)
    ticket = net(width, seed=seed)
    ticket.load_state_dict(early)
    apply_masks(ticket, masks)
    train(ticket, X, y, epochs=epochs - rewind_epochs, seed=seed + 1, masks=masks)
    rand = net(width, seed=seed + 100)
    apply_masks(rand, masks)
    train(rand, X, y, epochs=epochs - rewind_epochs, seed=seed + 1, masks=masks)
    return dense, acc(ticket, Xte, yte), acc(rand, Xte, yte)

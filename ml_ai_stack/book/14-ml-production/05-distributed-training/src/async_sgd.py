"""Asynchronous SGD with stale gradients, and batch size against learning rate (chapter 14.5, Steps 9 and 10)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits


# --------------------------------------------------------------------- a quadratic, to see the mechanism
def delayed_gd_quadratic(curvature: float, tau: int, lr: float, steps: int, x0: float = 1.0) -> np.ndarray:
    """Minimize f(x) = curvature * x^2 / 2 where the gradient applied at step t was computed at the iterate of step
    t - tau (a worker read the weights tau updates ago). tau = 0 is ordinary gradient descent. Returns x_0..x_steps."""
    xs = [x0]
    for t in range(steps):
        stale = xs[max(0, t - tau)]
        xs.append(xs[-1] - lr * curvature * stale)
    return np.array(xs)


def stability_limit(curvature: float, tau: int) -> float:
    """Largest stable learning rate for the delayed quadratic: lr * curvature < 2 sin(pi / (2 (2 tau + 1)))."""
    return float(2.0 * np.sin(np.pi / (2.0 * (2 * tau + 1))) / curvature)


# --------------------------------------------------------------------- a small network, parameter-server style
def digits_split(seed: int = 0, n_train: int = 1200):
    d = load_digits()
    X, y = (d.data / 16.0).astype(np.float32), d.target.astype(np.int64)
    idx = np.random.default_rng(seed).permutation(len(X))
    tr, te = idx[:n_train], idx[n_train:]
    return X[tr], y[tr], X[te], y[te]


def make_mlp(seed: int = 0, hidden: int = 32) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, hidden), nn.Tanh(), nn.Linear(hidden, 10))


def _flat_grad(model, X, y) -> torch.Tensor:
    model.zero_grad()
    nn.functional.cross_entropy(model(X), y).backward()
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()]).clone()


def _get(model) -> torch.Tensor:
    return torch.cat([p.data.reshape(-1) for p in model.parameters()]).clone()


def _set(model, flat: torch.Tensor) -> None:
    i = 0
    for p in model.parameters():
        p.data.copy_(flat[i:i + p.numel()].reshape(p.shape))
        i += p.numel()


def train_with_staleness(Xtr, ytr, tau: int, lr: float, updates: int = 300, batch: int = 64, seed: int = 0):
    """Each update applies a gradient computed on the weights as they were `tau` updates earlier (tau = 0 is plain
    synchronous SGD). Returns (final training loss, list of losses every 25 updates). Divergence shows up as inf/nan."""
    model = make_mlp(seed)
    rng = np.random.default_rng(seed)
    X, Y = torch.tensor(Xtr), torch.tensor(ytr)
    history = [_get(model)]                              # weights after each update
    losses = []
    for t in range(updates):
        stale_w = history[max(0, t - tau)]
        cur = _get(model)
        _set(model, stale_w)
        b = rng.integers(0, len(Xtr), batch)
        g = _flat_grad(model, X[b], Y[b])
        _set(model, cur - lr * g)
        history.append(_get(model))
        if t % 25 == 0 or t == updates - 1:
            with torch.no_grad():
                losses.append(float(nn.functional.cross_entropy(model(X), Y)))
    return losses[-1], losses


# --------------------------------------------------------------------- batch size and learning rate
def lr_schedule(step: int, base_lr: float, warmup_steps: int) -> float:
    """Linear warmup from 0 to base_lr over warmup_steps updates, constant afterwards."""
    return base_lr if warmup_steps <= 0 else base_lr * min(1.0, (step + 1) / warmup_steps)


def train_batch_lr(Xtr, ytr, Xte, yte, batch: int, lr: float, warmup_steps: int = 0, epochs: int = 30, target_loss: float = 0.5,
                   seed: int = 0):
    """Plain SGD for a fixed number of epochs. Returns dict(steps_to_target, final_loss, test_acc, diverged)."""
    model = make_mlp(seed)
    rng = np.random.default_rng(seed + 10_000)
    X, Y = torch.tensor(Xtr), torch.tensor(ytr)
    n = len(Xtr)
    step, hit = 0, None
    for _ in range(epochs):
        order = rng.permutation(n)
        for i in range(0, n - batch + 1, batch):
            idx = order[i:i + batch]
            cur_lr = lr_schedule(step, lr, warmup_steps)
            model.zero_grad()
            nn.functional.cross_entropy(model(X[idx]), Y[idx]).backward()
            with torch.no_grad():
                for p in model.parameters():
                    p -= cur_lr * p.grad
            step += 1
            with torch.no_grad():
                loss = float(nn.functional.cross_entropy(model(X), Y))
            if not np.isfinite(loss):
                return {"steps_to_target": None, "final_loss": float("inf"), "test_acc": 0.1, "diverged": True}
            if hit is None and loss <= target_loss:
                hit = step
    with torch.no_grad():
        acc = float((model(torch.tensor(Xte)).argmax(1).numpy() == yte).mean())
    return {"steps_to_target": hit, "final_loss": loss, "test_acc": acc, "diverged": False}

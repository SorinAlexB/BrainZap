"""Checkpoint extras: virtual epochs, warm starts, checkpoint selection (chapter 15.21)."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


def virtual_epoch_loop(n_rows: int, total_examples: int, ckpt_every: int, batch_size: int, seed: int = 0):
    """Count a training run in *examples*, not in passes over the data.

    The loop draws batches of rows (with wrap-around over a shuffled order) until `total_examples`
    examples have been seen, and records a checkpoint each time the count passes a multiple of `ckpt_every`.
    Returns (examples seen, steps, number of checkpoints).
    """
    rng = np.random.default_rng(seed)
    order, pos = rng.permutation(n_rows), 0
    seen = steps = ckpts = 0
    while seen < total_examples:
        b = min(batch_size, total_examples - seen)
        if pos + b > n_rows:
            order, pos = rng.permutation(n_rows), 0
        pos += b
        before, seen = seen, seen + b
        steps += 1
        ckpts += seen // ckpt_every - before // ckpt_every
    return seen, steps, ckpts


def make_drift_task(n: int, angle_deg: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two-class problem: the label is the sign of a noisy projection on a direction that rotates by `angle_deg`."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    a = np.radians(angle_deg)
    w = np.zeros(6)
    w[0], w[1] = np.cos(a), np.sin(a)
    y = (x @ w + 0.6 * rng.normal(size=n) > 0).astype(np.float32)
    return x.astype(np.float32), y


def small_net(hidden: int = 64) -> nn.Sequential:
    return nn.Sequential(nn.Linear(6, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))


def bce(net: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    with torch.no_grad():
        return float(nn.functional.binary_cross_entropy_with_logits(net(torch.tensor(x))[:, 0], torch.tensor(y)))


def accuracy(net: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    with torch.no_grad():
        return float(((net(torch.tensor(x))[:, 0] > 0).float() == torch.tensor(y)).float().mean())


def train_with_checkpoints(x, y, x_val, y_val, epochs: int = 300, every: int = 10, lr: float = 5e-3,
                           weight_decay: float = 0.0, seed: int = 0):
    """Full-batch training that keeps a deep copy of the model every `every` epochs.

    Returns (list of (epoch, validation loss, model copy), final model).
    """
    torch.manual_seed(seed)
    net = small_net()
    opt = torch.optim.Adam(net.parameters(), lr, weight_decay=weight_decay)
    X, Y = torch.tensor(x), torch.tensor(y)
    saved = []
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(net(X)[:, 0], Y).backward()
        opt.step()
        if ep % every == 0:
            saved.append((ep, bce(net, x_val, y_val), copy.deepcopy(net)))
    return saved, net


def best_checkpoint(saved):
    """The saved (epoch, validation loss, model) with the lowest validation loss."""
    return min(saved, key=lambda s: s[1])


def fine_tune(net: nn.Module, x, y, steps: int, lr: float) -> nn.Module:
    """Copy of `net` trained further by `steps` full-batch Adam steps on (x, y)."""
    net = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr)
    X, Y = torch.tensor(x), torch.tensor(y)
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(net(X)[:, 0], Y).backward()
        opt.step()
    return net

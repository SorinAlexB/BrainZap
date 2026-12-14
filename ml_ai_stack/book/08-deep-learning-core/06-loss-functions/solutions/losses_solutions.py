"""Reference solutions for the chapter 8.6 exercises.

Exercise 1 (Laplace). p(y | yhat) = exp(-|y - yhat| / b) / (2b), so
-ln p = |y - yhat| / b + ln(2b). With b fixed the second term is constant and
minimising the mean NLL is minimising mean |y - yhat|.

Exercise 3. The buggy loss feeds probabilities s in [0, 1] (summing to 1) to
CrossEntropyLoss as logits: loss = -s_y + ln(sum_k exp(s_k)). It is smallest
when s_y = 1 and every other s_k = 0, giving -1 + ln(e + K - 1). The model can
never push the loss lower, so training plateaus around this value even when
every prediction is right.

Exercise 5 (log-variance). The variance must be positive. Predicting
s = ln(var) lets the network output any real number, and var = exp(s) is
positive automatically; the loss 0.5 (s + (y - mu)^2 exp(-s)) is smooth in s.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from losses_scratch import huber, log_sigmoid


def grid_best_constant(y, loss_fn, grid) -> float:
    y = np.asarray(y, dtype=float)
    losses = [loss_fn(np.full_like(y, c), y) for c in grid]
    return float(grid[int(np.argmin(losses))])


def smooth_l1(pred, target, beta: float = 1.0) -> float:
    r = np.abs(np.asarray(pred, dtype=float) - np.asarray(target, dtype=float))
    return float(np.mean(np.where(r < beta, 0.5 * r ** 2 / beta, r - 0.5 * beta)))


def smooth_l1_via_huber(pred, target, beta: float = 1.0) -> float:
    return huber(pred, target, delta=beta) / beta


def double_softmax_floor(K: int) -> float:
    return float(-1.0 + np.log(np.e + K - 1))


def focal_loss(z, y, gamma: float = 2.0) -> float:
    """Mean binary focal loss from logits."""
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    log_pt = np.where(y == 1, log_sigmoid(z), log_sigmoid(-z))
    pt = np.exp(log_pt)
    return float(np.mean(-((1 - pt) ** gamma) * log_pt))


def fit_heteroscedastic(seed: int = 0, steps: int = 1500) -> float:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(800, 1))
    sigma = 0.05 + 0.3 * (x + 1) / 2
    y = np.sin(3 * x) + rng.normal(size=x.shape) * sigma
    X, Y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        out = net(X)
        mu, log_var = out[:, :1], out[:, 1:]
        loss = 0.5 * (log_var + (Y - mu) ** 2 * torch.exp(-log_var)).mean()
        loss.backward()
        opt.step()
    grid = torch.linspace(-0.95, 0.95, 50).reshape(-1, 1)
    with torch.no_grad():
        pred_sigma = torch.exp(0.5 * net(grid)[:, 1]).numpy()
    true_sigma = 0.05 + 0.3 * (grid.numpy().ravel() + 1) / 2
    return float(np.corrcoef(pred_sigma, true_sigma)[0, 1])

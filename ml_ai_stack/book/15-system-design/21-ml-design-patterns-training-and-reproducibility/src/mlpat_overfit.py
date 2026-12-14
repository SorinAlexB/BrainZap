"""Useful Overfitting: learn a deterministic function exactly (chapter 15.21)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

G = 9.81


def projectile_range(v: np.ndarray, theta_deg: np.ndarray) -> np.ndarray:
    """Range of a projectile on flat ground without air drag: v^2 sin(2 theta) / g."""
    return v**2 * np.sin(2 * np.radians(theta_deg)) / G


def make_grid(n_v: int = 21, n_theta: int = 17) -> tuple[np.ndarray, np.ndarray]:
    """Full grid of inputs (v in [5, 45] m/s, theta in [5, 85] degrees) and the simulator's output."""
    v, th = np.meshgrid(np.linspace(5, 45, n_v), np.linspace(5, 85, n_theta), indexing="ij")
    x = np.c_[v.ravel(), th.ravel()]
    return x, projectile_range(x[:, 0], x[:, 1])


def scale_inputs(x: np.ndarray) -> np.ndarray:
    """Map (v, theta) to roughly [-1, 1] x [-1, 1]."""
    return np.c_[(x[:, 0] - 25) / 20, (x[:, 1] - 45) / 40]


def mlp2(hidden: int = 64, n_in: int = 2, depth: int = 3, act=nn.Tanh) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(n_in, hidden), act()]
    for _ in range(depth - 1):
        layers += [nn.Linear(hidden, hidden), act()]
    return nn.Sequential(*layers, nn.Linear(hidden, 1))


def fit_to_table(x: np.ndarray, y: np.ndarray, hidden: int = 64, steps: int = 6000, lr: float = 1e-2,
                 weight_decay: float = 0.0, seed: int = 0) -> nn.Module:
    """Train with no validation split and no early stopping: the goal is to reproduce the table, not generalise."""
    torch.manual_seed(seed)
    net = mlp2(hidden)
    opt = torch.optim.Adam(net.parameters(), lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    X = torch.tensor(scale_inputs(x), dtype=torch.float32)
    Y = torch.tensor(y / y.max(), dtype=torch.float32)[:, None]
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.mse_loss(net(X), Y).backward()
        opt.step()
        sched.step()
    net.y_scale = float(y.max())
    return net


def predict_table(net: nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.tensor(scale_inputs(x), dtype=torch.float32))[:, 0].numpy() * net.y_scale


def logistic_map_after(x0: np.ndarray, r: float, steps: int = 20) -> np.ndarray:
    """x_{n+1} = r x_n (1 - x_n), iterated `steps` times."""
    x = np.asarray(x0, dtype=float).copy()
    for _ in range(steps):
        x = r * x * (1 - x)
    return x


def fit_1d(x: np.ndarray, y: np.ndarray, hidden: int = 64, steps: int = 4000, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    net = mlp2(hidden, n_in=1)
    opt = torch.optim.Adam(net.parameters(), 5e-3)
    X, Y = torch.tensor(x, dtype=torch.float32)[:, None] * 2 - 1, torch.tensor(y, dtype=torch.float32)[:, None]
    for _ in range(steps):
        opt.zero_grad()
        nn.functional.mse_loss(net(X), Y).backward()
        opt.step()
    return net


def predict_1d(net: nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.tensor(x, dtype=torch.float32)[:, None] * 2 - 1)[:, 0].numpy()


def fit_pinn_decay(t_max: float = 2.0, n_colloc: int = 40, hidden: int = 16, steps: int = 2500, seed: int = 0) -> nn.Module:
    """Physics-informed network for u'(t) = -u(t), u(0) = 1 on [0, t_max], with no solution data.

    Loss = mean over collocation points of (u'(t) + u(t))^2, plus (u(0) - 1)^2. The derivative comes from autograd.
    """
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    t = torch.linspace(0, t_max, n_colloc)[:, None].requires_grad_(True)
    zero = torch.zeros(1, 1)
    for _ in range(steps):
        opt.zero_grad()
        u = net(t)
        du = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
        loss = ((du + u) ** 2).mean() + (net(zero) - 1).pow(2).mean()
        loss.backward()
        opt.step()
    return net


def eval_u(net: nn.Module, t: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.tensor(t, dtype=torch.float32)[:, None])[:, 0].numpy()

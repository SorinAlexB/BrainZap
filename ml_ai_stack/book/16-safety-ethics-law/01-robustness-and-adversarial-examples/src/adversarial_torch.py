"""FGSM, PGD and PGD adversarial training for any PyTorch classifier (L-infinity, inputs in [0, 1])."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def fgsm_torch(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    """One signed-gradient step of size eps on the cross-entropy loss, clipped to [0, 1]."""
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    (g,) = torch.autograd.grad(loss, x)
    return (x + eps * g.sign()).clamp(0, 1).detach()


def pgd_torch(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float,
              steps: int = 20, alpha: float | None = None, seed: int = 0) -> torch.Tensor:
    """PGD with a uniform random start in the eps-ball; step size defaults to 2.5 * eps / steps."""
    alpha = 2.5 * eps / steps if alpha is None else alpha
    gen = torch.Generator().manual_seed(seed)
    x_adv = (x + (torch.rand(x.shape, generator=gen) * 2 - 1) * eps).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        (g,) = torch.autograd.grad(loss, x_adv)
        x_adv = x_adv.detach() + alpha * g.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
    return x_adv.detach()


def make_mlp(d_in: int = 64, hidden: int = 128, k: int = 10, seed: int = 0) -> torch.nn.Module:
    """A one-hidden-layer ReLU network with seeded initial weights."""
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(d_in, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, k))


def train_torch(x: torch.Tensor, y: torch.Tensor, adv_eps: float = 0.0, epochs: int = 60,
                pgd_steps: int = 7, batch: int = 128, lr: float = 1e-2, seed: int = 0) -> torch.nn.Module:
    """Train an MLP with Adam; if adv_eps > 0, train on PGD examples made against the current model (Madry et al.)."""
    model = make_mlp(x.shape[1], 128, int(y.max()) + 1, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        perm = torch.randperm(len(x), generator=gen)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb, yb = x[idx], y[idx]
            if adv_eps > 0:
                xb = pgd_torch(model, xb, yb, adv_eps, steps=pgd_steps, seed=epoch * 1000 + i)
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
    return model


def accuracy_torch(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """Fraction of rows classified correctly."""
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()

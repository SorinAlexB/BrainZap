"""Reference solutions for the chapter 8.12 exercises."""
from __future__ import annotations

import copy

import torch
from torch import nn

from deep_theory import bce_loss, count_linear_regions, hvp, loss_barrier, mlp, top_hessian_eigenvalue


def max_regions_shallow(width: int) -> int:
    """Upper bound on linear pieces of a one-hidden-layer ReLU net with a scalar input: one kink per unit."""
    return width + 1


def sawtooth_shallow_units(depth: int) -> int:
    """Units a one-hidden-layer network needs to represent the depth-k sawtooth exactly: one per interior
    kink, 2^k - 1."""
    return 2 ** depth - 1


def hessian_trace(model, loss_fn, n_samples: int = 50, seed: int = 0) -> float:
    """Hutchinson's estimator: tr(H) = E[v^T H v] for Rademacher v."""
    params = list(model.parameters())
    n = sum(p.numel() for p in params)
    g = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(n_samples):
        v = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float()
        total += float(v @ hvp(loss_fn, params, v))
    return total / n_samples


def permute_hidden(model: nn.Sequential, perm: torch.Tensor) -> nn.Sequential:
    """Permute the units of the first hidden layer of an MLP (Linear, act, Linear, ...): reorder the rows of
    the first weight and bias and the columns of the next weight. The function is unchanged."""
    m = copy.deepcopy(model)
    l1, l2 = m[0], m[2]
    with torch.no_grad():
        l1.weight[:] = l1.weight[perm]
        l1.bias[:] = l1.bias[perm]
        l2.weight[:] = l2.weight[:, perm]
    return m


def sam_step(model, loss_fn, opt, rho: float = 0.05):
    """One sharpness-aware minimisation step: move to θ + ρ g/||g||, take the gradient there, restore θ and
    apply that gradient."""
    loss = loss_fn()
    opt.zero_grad()
    loss.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    norm = torch.sqrt(sum((g ** 2).sum() for g in grads)) + 1e-12
    with torch.no_grad():
        eps = [rho * g / norm for g in grads]
        for p, e in zip(model.parameters(), eps):
            p.add_(e)
    opt.zero_grad()
    loss_fn().backward()
    with torch.no_grad():
        for p, e in zip(model.parameters(), eps):
            p.sub_(e)
    opt.step()
    return loss.item()

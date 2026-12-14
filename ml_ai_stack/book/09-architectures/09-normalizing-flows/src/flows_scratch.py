"""Normalizing flows from scratch (chapter 9.9).

Convention: a flow f maps data x to a base variable z = f(x) with a standard
Gaussian density, and

    log p(x) = log N(f(x); 0, I) + log |det J_f(x)|.

Sampling runs the inverse: draw z ~ N(0, I) and return f^{-1}(z).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

LOG_2PI = math.log(2 * math.pi)


def std_normal_logpdf(z: torch.Tensor) -> torch.Tensor:
    """log N(z; 0, I), summed over the last dimension."""
    return -0.5 * (z ** 2).sum(-1) - 0.5 * z.shape[-1] * LOG_2PI


class AffineCoupling(nn.Module):
    """RealNVP affine coupling layer.

    Coordinates where mask == 1 pass through unchanged and condition a scale s
    and shift t for the other coordinates:
        y = m * x + (1 - m) * (x * exp(s(m*x)) + t(m*x)).
    The Jacobian is triangular, so log|det J| = sum of s over the changed coordinates.
    """

    def __init__(self, mask: torch.Tensor, hidden: int = 64):
        super().__init__()
        dim = mask.numel()
        self.register_buffer("mask", mask.float())
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * dim),
        )
        nn.init.zeros_(self.net[-1].weight)   # start as the identity map
        nn.init.zeros_(self.net[-1].bias)

    def _s_t(self, x_masked: torch.Tensor):
        s, t = self.net(x_masked).chunk(2, dim=-1)
        s = torch.tanh(s) * (1 - self.mask)   # bounded scales keep training stable
        t = t * (1 - self.mask)
        return s, t

    def forward(self, x: torch.Tensor):
        s, t = self._s_t(x * self.mask)
        y = x * self.mask + (1 - self.mask) * (x * torch.exp(s) + t)
        return y, s.sum(-1)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        s, t = self._s_t(y * self.mask)   # y and x agree on the masked part
        return y * self.mask + (1 - self.mask) * ((y - t) * torch.exp(-s))


class RealNVP(nn.Module):
    """A stack of affine couplings with alternating masks, for 2-D data."""

    def __init__(self, n_layers: int = 8, hidden: int = 64, dim: int = 2):
        super().__init__()
        masks = []
        for i in range(n_layers):
            m = torch.zeros(dim)
            m[i % dim] = 1.0
            masks.append(m)
        self.layers = nn.ModuleList(AffineCoupling(m, hidden) for m in masks)
        self.dim = dim

    def forward(self, x: torch.Tensor):
        """Return (z, log|det J_f(x)|)."""
        logdet = torch.zeros(x.shape[0])
        for layer in self.layers:
            x, ld = layer(x)
            logdet = logdet + ld
        return x, logdet

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        for layer in reversed(self.layers):
            z = layer.inverse(z)
        return z

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        z, logdet = self(x)
        return std_normal_logpdf(z) + logdet

    @torch.no_grad()
    def sample(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.inverse(torch.randn(n, self.dim, generator=generator))


class PlanarFlow(nn.Module):
    """Planar flow of Rezende and Mohamed (2015): f(z) = z + u * tanh(w.z + b).

    log|det J| = log|1 + u_hat . (1 - tanh^2(w.z + b)) w|. The map is invertible
    when w.u >= -1; `u_hat` modifies u to guarantee that. There is no closed-form
    inverse, so planar flows are used where you sample z and need log q of f(z).
    """

    def __init__(self, dim: int = 2):
        super().__init__()
        self.w = nn.Parameter(torch.randn(dim) * 0.5)
        self.u = nn.Parameter(torch.randn(dim) * 0.5)
        self.b = nn.Parameter(torch.zeros(()))

    def u_hat(self) -> torch.Tensor:
        wu = self.w @ self.u
        m = -1 + torch.nn.functional.softplus(wu)   # m(wu) > -1
        return self.u + (m - wu) * self.w / (self.w @ self.w)

    def forward(self, z: torch.Tensor):
        u = self.u_hat()
        a = z @ self.w + self.b
        out = z + u * torch.tanh(a)[:, None]
        psi = (1 - torch.tanh(a) ** 2)[:, None] * self.w
        logdet = torch.log(torch.abs(1 + psi @ u))
        return out, logdet


def logdet_bruteforce(fn, x: torch.Tensor) -> torch.Tensor:
    """log|det J| per sample, from the full Jacobian computed by autograd.

    fn maps a (1, D) tensor to a (1, D) tensor (or a tuple whose first item is that).
    This costs O(D^3) per sample: fine as a check, hopeless for images.
    """
    out = []
    for xi in x:
        def f1(v):
            y = fn(v[None])
            return (y[0] if isinstance(y, tuple) else y)[0]
        J = torch.autograd.functional.jacobian(f1, xi)
        out.append(torch.linalg.slogdet(J).logabsdet)
    return torch.stack(out)


def train_flow(flow: nn.Module, data: torch.Tensor, steps: int = 1500, batch: int = 256,
               lr: float = 1e-3, seed: int = 0) -> list[float]:
    """Maximum likelihood: minimise the mean negative log-likelihood with Adam."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(flow.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, data.shape[0], (batch,), generator=g)
        loss = -flow.log_prob(data[idx]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses

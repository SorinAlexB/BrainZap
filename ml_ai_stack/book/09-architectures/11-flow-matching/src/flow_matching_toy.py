"""Conditional flow matching and rectified flow on 2-D data (chapter 9.11).

Time convention (Lipman et al. 2023, Liu et al. 2023): t runs from 0 to 1,
x_0 is noise from N(0, I) and x_1 is data. The straight-line path is

    x_t = (1 - t) x_0 + t x_1,     its velocity  u = x_1 - x_0.

A velocity function `v_fn(x, t)` takes x of shape (n, d) and t of shape (n,)
and returns a tensor of shape (n, d). Diffusion (chapter 9.10) runs time the
other way, from data at t = 0 to noise at t = T.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

LOG_2PI = math.log(2 * math.pi)


# ---------------------------------------------------------------- the path

def interpolate(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """x_t = (1 - t) x_0 + t x_1, with t of shape (n,)."""
    return (1 - t)[:, None] * x0 + t[:, None] * x1


def cfm_loss(v_fn, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Conditional flow matching loss: mean over the batch of ||v(x_t, t) - (x_1 - x_0)||^2."""
    xt = interpolate(x0, x1, t)
    return ((v_fn(xt, t) - (x1 - x0)) ** 2).sum(-1).mean()


# ---------------------------------------------------------------- exact velocity for Gaussian data

def gaussian_velocity_oracle(mu: torch.Tensor, cov: torch.Tensor):
    """The exact marginal velocity E[x_1 - x_0 | x_t = x] for x_0 ~ N(0, I), x_1 ~ N(mu, cov).

    x_t is Gaussian with mean t mu and covariance C_t = (1-t)^2 I + t^2 cov, and
    Cov(x_1 - x_0, x_t) = t cov - (1-t) I, so
        v(x, t) = mu + (t cov - (1-t) I) C_t^{-1} (x - t mu).
    """
    d = mu.numel()
    eye = torch.eye(d, dtype=cov.dtype)

    def v_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t = t.to(cov.dtype)[:, None, None]
        c_t = (1 - t) ** 2 * eye + t ** 2 * cov                  # (n, d, d)
        k_t = t * cov - (1 - t) * eye
        a_t = k_t @ torch.linalg.inv(c_t)
        r = (x.to(cov.dtype) - t[:, :, 0] * mu)[:, :, None]
        return (mu + (a_t @ r)[:, :, 0]).to(x.dtype)

    return v_fn


# ---------------------------------------------------------------- network and training

def time_features(t: torch.Tensor, dim: int = 32, max_freq: float = 1000.0) -> torch.Tensor:
    """Sinusoidal features of a continuous time t in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(math.log(max_freq) * torch.arange(half, dtype=torch.float32) / (half - 1))
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class VelocityNet(nn.Module):
    """A small MLP v_theta(x, t)."""

    def __init__(self, dim: int = 2, hidden: int = 128, t_dim: int = 32):
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(
            nn.Linear(dim + t_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, time_features(t, self.t_dim)], dim=1))


def train_cfm(model: nn.Module, data: torch.Tensor, steps: int = 3000, batch: int = 256,
              lr: float = 2e-3, seed: int = 0, noise: torch.Tensor | None = None) -> list[float]:
    """Train v_theta with the conditional flow matching loss.

    By default x_0 ~ N(0, I) is drawn independently of the data point x_1.
    If `noise` is given, (noise[i], data[i]) are fixed pairs: this is how
    rectified flow's reflow step retrains on pairs produced by a first model.
    """
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(data), (batch,), generator=g)
        x1 = data[idx]
        x0 = noise[idx] if noise is not None else torch.randn(x1.shape, generator=g)
        t = torch.rand(batch, generator=g)
        loss = cfm_loss(model, x0, x1, t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        losses.append(loss.item())
    return losses


# ---------------------------------------------------------------- ODE solvers

@torch.no_grad()
def euler_sample(v_fn, x0: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Integrate dx/dt = v(x, t) from t = 0 to 1 with n_steps Euler steps."""
    x, h = x0.clone(), 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((len(x),), k * h, dtype=x.dtype)
        x = x + h * v_fn(x, t)
    return x


@torch.no_grad()
def midpoint_sample(v_fn, x0: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Second-order (midpoint) solver: two velocity evaluations per step."""
    x, h = x0.clone(), 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((len(x),), k * h, dtype=x.dtype)
        x_mid = x + 0.5 * h * v_fn(x, t)
        x = x + h * v_fn(x_mid, t + 0.5 * h)
    return x


@torch.no_grad()
def straightness(v_fn, x0: torch.Tensor, n_steps: int = 100) -> float:
    """Liu et al.'s straightness: mean over the path of ||(x_1 - x_0) - v(x_t, t)||^2.

    Measured along the Euler trajectory that starts at x0; it is 0 exactly when
    every trajectory is a straight line travelled at constant speed.
    """
    x, h, vs, xs = x0.clone(), 1.0 / n_steps, [], [x0.clone()]
    for k in range(n_steps):
        t = torch.full((len(x),), k * h, dtype=x.dtype)
        v = v_fn(x, t)
        vs.append(v)
        x = x + h * v
    disp = x - x0
    return torch.stack([((disp - v) ** 2).sum(-1).mean() for v in vs]).mean().item()


# ---------------------------------------------------------------- likelihood via the trace

def divergence(v_fn, x: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (v(x, t), exact divergence tr(dv/dx)) using one backward pass per dimension."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        v = v_fn(x, t)
        div = torch.zeros(len(x), dtype=v.dtype)
        for i in range(x.shape[1]):
            div = div + torch.autograd.grad(v[:, i].sum(), x, retain_graph=True)[0][:, i]
    return v.detach(), div.detach()


def log_prob_ode(v_fn, x1: torch.Tensor, n_steps: int = 100) -> torch.Tensor:
    """log p_1(x1) by integrating the flow backwards from t = 1 to t = 0 (RK4).

    Along a trajectory d log p_t(x(t)) / dt = -tr(dv/dx), so
        log p_1(x(1)) = log N(x(0); 0, I) - integral_0^1 tr(dv/dx) dt.
    The augmented state (x, integral of divergence) is integrated backwards.
    """
    def f(x, t):
        tt = torch.full((len(x),), t, dtype=x.dtype)
        return divergence(v_fn, x, tt)

    x, acc, h = x1.clone(), torch.zeros(len(x1), dtype=x1.dtype), -1.0 / n_steps
    for k in range(n_steps):
        t = 1.0 + k * h
        v1, d1 = f(x, t)
        v2, d2 = f(x + 0.5 * h * v1, t + 0.5 * h)
        v3, d3 = f(x + 0.5 * h * v2, t + 0.5 * h)
        v4, d4 = f(x + h * v3, t + h)
        x = x + h / 6 * (v1 + 2 * v2 + 2 * v3 + v4)
        acc = acc + h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)   # integral from 1 down to t
    # acc = integral_1^0 div dt = -integral_0^1 div dt
    log_p0 = -0.5 * (x ** 2).sum(-1) - 0.5 * x.shape[1] * LOG_2PI
    return log_p0 + acc


# ---------------------------------------------------------------- sample metrics

def mmd2_rbf(x: torch.Tensor, y: torch.Tensor, sigmas=(0.1, 0.3, 1.0)) -> float:
    """Biased squared MMD with a sum of RBF kernels: near 0 when both samples share a distribution."""
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s * s)) for s in sigmas)
    return (k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()).item()


def near_data(samples: torch.Tensor, ref: torch.Tensor, radius: float = 0.2) -> float:
    """Fraction of samples within `radius` of some reference point."""
    return (torch.cdist(samples, ref).min(dim=1).values < radius).float().mean().item()

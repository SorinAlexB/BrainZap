"""Denoising diffusion probabilistic models (DDPM) on 2-D data (chapter 9.10).

Index convention: time steps t = 1..T. Arrays are stored with a dummy entry at
index 0 (beta_0 = 0, alpha_bar_0 = 1), so `alpha_bars[t]` is alpha_bar_t and
x_0 is clean data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


# ---------------------------------------------------------------- noise schedules

@dataclass
class Schedule:
    betas: torch.Tensor        # shape (T+1,), betas[0] = 0
    alphas: torch.Tensor       # 1 - betas
    alpha_bars: torch.Tensor   # cumulative products, alpha_bars[0] = 1

    @property
    def T(self) -> int:
        return len(self.betas) - 1


def _from_betas(betas: torch.Tensor) -> Schedule:
    betas = torch.cat([torch.zeros(1, dtype=betas.dtype), betas])
    alphas = 1 - betas
    return Schedule(betas, alphas, torch.cumprod(alphas, dim=0))


def linear_schedule(T: int = 1000, beta_1: float = 1e-4, beta_T: float = 0.02) -> Schedule:
    """Linearly increasing betas, the schedule of Ho et al. (2020)."""
    return _from_betas(torch.linspace(beta_1, beta_T, T, dtype=torch.float64))


def cosine_schedule(T: int = 1000, s: float = 0.008, max_beta: float = 0.999) -> Schedule:
    """alpha_bar_t = f(t)/f(0) with f(t) = cos^2(((t/T) + s)/(1 + s) * pi/2) (Nichol and Dhariwal 2021)."""
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=max_beta)
    return _from_betas(betas)


# ---------------------------------------------------------------- forward process

def q_sample(x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor, sched: Schedule) -> torch.Tensor:
    """Closed form x_t = sqrt(alpha_bar_t) x0 + sqrt(1 - alpha_bar_t) eps. t has shape (n,)."""
    ab = sched.alpha_bars[t].to(x0.dtype)[:, None]
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps


def forward_chain(x0: torch.Tensor, sched: Schedule, keep: list[int],
                  generator: torch.Generator | None = None) -> dict[int, torch.Tensor]:
    """Run x_t = sqrt(1 - beta_t) x_{t-1} + sqrt(beta_t) noise one step at a time.

    Returns {t: x_t} for the steps in `keep`. Used only to verify q_sample.
    """
    x = x0.clone()
    out = {}
    for t in range(1, sched.T + 1):
        b = sched.betas[t].item()
        x = math.sqrt(1 - b) * x + math.sqrt(b) * torch.randn(x.shape, generator=generator, dtype=x.dtype)
        if t in keep:
            out[t] = x.clone()
    return out


def posterior_coefficients(sched: Schedule, t: int) -> tuple[float, float, float]:
    """q(x_{t-1} | x_t, x_0) = N(c0 * x_0 + ct * x_t, var). Returns (c0, ct, var)."""
    ab_t, ab_prev = sched.alpha_bars[t].item(), sched.alpha_bars[t - 1].item()
    b, a = sched.betas[t].item(), sched.alphas[t].item()
    c0 = math.sqrt(ab_prev) * b / (1 - ab_t)
    ct = math.sqrt(a) * (1 - ab_prev) / (1 - ab_t)
    var = (1 - ab_prev) / (1 - ab_t) * b
    return c0, ct, var


# ---------------------------------------------------------------- the denoiser

def time_embedding(t: torch.Tensor, dim: int = 32, max_period: float = 10_000.0) -> torch.Tensor:
    """Sinusoidal features of the step t, as in the Transformer's positional encoding."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class EpsNet(nn.Module):
    """A small MLP that predicts the noise eps from (x_t, t)."""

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
        return self.net(torch.cat([x, time_embedding(t, self.t_dim)], dim=1))


def train_ddpm(model: nn.Module, data: torch.Tensor, sched: Schedule, steps: int = 3000,
               batch: int = 256, lr: float = 2e-3, seed: int = 0) -> list[float]:
    """The simple loss of Ho et al.: E || eps - eps_theta(x_t, t) ||^2, t uniform in 1..T."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    losses = []
    for _ in range(steps):
        x0 = data[torch.randint(0, len(data), (batch,), generator=g)]
        t = torch.randint(1, sched.T + 1, (batch,), generator=g)
        eps = torch.randn(x0.shape, generator=g)
        loss = ((model(q_sample(x0, t, eps, sched), t) - eps) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        losses.append(loss.item())
    return losses


# ---------------------------------------------------------------- samplers

@torch.no_grad()
def ddpm_sample(eps_fn, sched: Schedule, n: int, dim: int = 2,
                generator: torch.Generator | None = None, dtype=torch.float32) -> torch.Tensor:
    """Ancestral sampling with sigma_t^2 = beta_t:
    x_{t-1} = (x_t - beta_t / sqrt(1 - alpha_bar_t) * eps) / sqrt(alpha_t) + sigma_t z.
    """
    x = torch.randn(n, dim, generator=generator, dtype=dtype)
    for t in range(sched.T, 0, -1):
        tt = torch.full((n,), t, dtype=torch.long)
        b, a, ab = (sched.betas[t].item(), sched.alphas[t].item(), sched.alpha_bars[t].item())
        mean = (x - b / math.sqrt(1 - ab) * eps_fn(x, tt)) / math.sqrt(a)
        noise = torch.randn(x.shape, generator=generator, dtype=dtype) if t > 1 else 0.0
        x = mean + math.sqrt(b) * noise
    return x


@torch.no_grad()
def ddim_sample(eps_fn, sched: Schedule, n: int, n_steps: int = 50, dim: int = 2,
                generator: torch.Generator | None = None, dtype=torch.float32,
                clip_x0: float | None = None) -> torch.Tensor:
    """Deterministic DDIM (eta = 0) on an evenly spaced subset of the T steps.

    If clip_x0 is given, the estimate of x_0 is clamped to [-clip_x0, clip_x0] and
    eps is recomputed to match. This guards against the huge amplification of
    network error by 1 / sqrt(alpha_bar_t) when alpha_bar_T is close to 0.
    """
    ts = torch.linspace(sched.T, 0, n_steps + 1).round().long().tolist()
    x = torch.randn(n, dim, generator=generator, dtype=dtype)
    for t, s in zip(ts[:-1], ts[1:]):
        ab_t, ab_s = sched.alpha_bars[t].item(), sched.alpha_bars[s].item()
        eps = eps_fn(x, torch.full((n,), t, dtype=torch.long))
        x0_hat = (x - math.sqrt(1 - ab_t) * eps) / math.sqrt(ab_t)
        if clip_x0 is not None:
            x0_hat = x0_hat.clamp(-clip_x0, clip_x0)
            eps = (x - math.sqrt(ab_t) * x0_hat) / math.sqrt(1 - ab_t)
        x = math.sqrt(ab_s) * x0_hat + math.sqrt(1 - ab_s) * eps
    return x


def gaussian_eps_oracle(mu: torch.Tensor, cov: torch.Tensor, sched: Schedule):
    """The exact minimiser of the noise-prediction loss when x_0 ~ N(mu, cov).

    x_t ~ N(sqrt(ab) mu, ab cov + (1 - ab) I) and
    E[eps | x_t] = sqrt(1 - ab) (ab cov + (1 - ab) I)^{-1} (x_t - sqrt(ab) mu).
    """
    eye = torch.eye(len(mu), dtype=cov.dtype)

    def eps_fn(x, t):
        out = torch.empty_like(x)
        for tv in t.unique().tolist():
            ab = sched.alpha_bars[tv].item()
            m = ab * cov + (1 - ab) * eye
            idx = t == tv
            r = x[idx] - math.sqrt(ab) * mu
            out[idx] = math.sqrt(1 - ab) * torch.linalg.solve(m, r.T).T
        return out

    return eps_fn


def mmd2_rbf(x: torch.Tensor, y: torch.Tensor, sigmas=(0.1, 0.3, 1.0)) -> float:
    """Biased squared MMD with a sum of RBF kernels: 0 when the samples come from one distribution."""
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s * s)) for s in sigmas)
    return (k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()).item()

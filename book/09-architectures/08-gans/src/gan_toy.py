"""Generative adversarial networks on 2-D toy data (chapter 9.8).

Everything is small enough to train on a laptop CPU in seconds:
a ring of Gaussians as the data, two little MLPs as generator and
discriminator, the original and non-saturating GAN losses, WGAN-GP,
and the metrics we use to judge samples (mode coverage and MMD).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- data

def ring_centers(n_modes: int = 8, radius: float = 2.0) -> torch.Tensor:
    """Centres of `n_modes` Gaussians evenly spaced on a circle, shape (n_modes, 2)."""
    ang = 2 * math.pi * torch.arange(n_modes, dtype=torch.float32) / n_modes
    return torch.stack([radius * torch.cos(ang), radius * torch.sin(ang)], dim=1)


def ring_of_gaussians(n: int, n_modes: int = 8, radius: float = 2.0, std: float = 0.1,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """n samples from an equal-weight mixture of isotropic Gaussians on a ring."""
    idx = torch.randint(0, n_modes, (n,), generator=generator)
    centers = ring_centers(n_modes, radius)[idx]
    return centers + std * torch.randn(n, 2, generator=generator)


def make_mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    """Two hidden layers with LeakyReLU, the usual small GAN building block."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LeakyReLU(0.2),
        nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
        nn.Linear(hidden, out_dim),
    )


# ---------------------------------------------------------------- theory on a grid

def gaussian_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Density of N(mu, sigma^2) at x."""
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def optimal_discriminator(p_data: np.ndarray, p_g: np.ndarray) -> np.ndarray:
    """D*(x) = p_data(x) / (p_data(x) + p_g(x)), the best discriminator for a fixed generator."""
    return p_data / (p_data + p_g)


def gan_value(d: np.ndarray, p_data: np.ndarray, p_g: np.ndarray, dx: float) -> float:
    """V(D, G) = E_data[log D] + E_g[log(1 - D)], by a Riemann sum on a grid."""
    eps = 1e-300
    return float(np.sum(p_data * np.log(d + eps) + p_g * np.log(1 - d + eps)) * dx)


def js_divergence(p: np.ndarray, q: np.ndarray, dx: float) -> float:
    """Jensen-Shannon divergence (natural log) of two densities sampled on a grid."""
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return np.sum(a[mask] * np.log(a[mask] / b[mask])) * dx

    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


# ---------------------------------------------------------------- losses (all from logits)

def d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Discriminator loss -E[log D(x)] - E[log(1 - D(G(z)))], with D = sigmoid(logit).

    Uses -log sigmoid(l) = softplus(-l) and -log(1 - sigmoid(l)) = softplus(l),
    which never takes the log of a number that rounded to 0.
    """
    return F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()


def g_loss_minimax(fake_logits: torch.Tensor) -> torch.Tensor:
    """The original generator objective: minimise E[log(1 - D(G(z)))]."""
    return -F.softplus(fake_logits).mean()


def g_loss_nonsaturating(fake_logits: torch.Tensor) -> torch.Tensor:
    """The non-saturating generator objective: minimise -E[log D(G(z))]."""
    return F.softplus(-fake_logits).mean()


def gradient_penalty(critic: nn.Module, real: torch.Tensor, fake: torch.Tensor,
                     generator: torch.Generator | None = None) -> torch.Tensor:
    """WGAN-GP penalty E[(||grad f(x_hat)|| - 1)^2] on random points between real and fake."""
    eps = torch.rand(real.shape[0], 1, generator=generator)
    x_hat = (eps * real + (1 - eps) * fake).requires_grad_(True)
    out = critic(x_hat)
    (grad,) = torch.autograd.grad(out.sum(), x_hat, create_graph=True)
    return ((grad.norm(dim=1) - 1) ** 2).mean()


# ---------------------------------------------------------------- training

@dataclass
class GANResult:
    generator: nn.Module
    discriminator: nn.Module
    d_losses: list[float] = field(default_factory=list)
    g_losses: list[float] = field(default_factory=list)


def train_gan(sample_real, steps: int = 1500, batch: int = 256, z_dim: int = 2,
              hidden: int = 64, lr: float = 1e-3, loss: str = "nonsaturating",
              n_critic: int = 5, gp_weight: float = 0.1, seed: int = 0) -> GANResult:
    """Alternate one discriminator update (or n_critic for WGAN-GP) and one generator update.

    sample_real(n, generator) must return a (n, 2) tensor of real data.
    loss is "nonsaturating", "minimax" or "wgan-gp".
    """
    if loss not in ("nonsaturating", "minimax", "wgan-gp"):
        raise ValueError(f"unknown loss {loss!r}")
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    G = make_mlp(z_dim, hidden, 2)
    D = make_mlp(2, hidden, 1)
    betas = (0.5, 0.9) if loss == "wgan-gp" else (0.5, 0.999)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=betas)
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=betas)
    res = GANResult(G, D)
    d_steps = n_critic if loss == "wgan-gp" else 1
    for _ in range(steps):
        for _ in range(d_steps):
            real = sample_real(batch, g)
            fake = G(torch.randn(batch, z_dim, generator=g)).detach()
            if loss == "wgan-gp":
                ld = D(fake).mean() - D(real).mean() + gp_weight * gradient_penalty(D, real, fake, g)
            else:
                ld = d_loss(D(real), D(fake))
            opt_d.zero_grad()
            ld.backward()
            opt_d.step()
        fake_logits = D(G(torch.randn(batch, z_dim, generator=g)))
        if loss == "wgan-gp":
            lg = -fake_logits.mean()
        elif loss == "minimax":
            lg = g_loss_minimax(fake_logits)
        else:
            lg = g_loss_nonsaturating(fake_logits)
        opt_g.zero_grad()
        lg.backward()
        opt_g.step()
        res.d_losses.append(ld.item())
        res.g_losses.append(lg.item())
    return res


@torch.no_grad()
def sample(G: nn.Module, n: int, z_dim: int = 2, seed: int = 123) -> torch.Tensor:
    """Draw n generator samples with a fixed noise seed."""
    z = torch.randn(n, z_dim, generator=torch.Generator().manual_seed(seed))
    return G(z)


# ---------------------------------------------------------------- metrics

def mode_report(samples: torch.Tensor, centers: torch.Tensor, std: float,
                k: float = 3.0, min_count: int = 20) -> tuple[int, float, list[int]]:
    """(modes covered, fraction of high-quality samples, counts per mode).

    A sample is high quality if it lies within k*std of its nearest centre.
    A mode is covered if at least min_count high-quality samples land on it.
    """
    d = torch.cdist(samples, centers)
    dist, idx = d.min(dim=1)
    good = dist < k * std
    counts = torch.bincount(idx[good], minlength=len(centers)).tolist()
    covered = sum(c >= min_count for c in counts)
    return covered, good.float().mean().item(), counts


def mmd2_rbf(x: torch.Tensor, y: torch.Tensor, sigmas=(0.1, 0.3, 1.0)) -> float:
    """Biased estimate of the squared maximum mean discrepancy with a sum of RBF kernels.

    MMD^2 = E k(x,x') + E k(y,y') - 2 E k(x,y); it is 0 when the two
    distributions are equal (for these characteristic kernels).
    """
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s * s)) for s in sigmas)

    return (k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()).item()

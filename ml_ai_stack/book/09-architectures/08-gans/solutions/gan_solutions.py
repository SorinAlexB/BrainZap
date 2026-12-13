"""Reference solutions for the chapter 9.8 exercises.

Exercise 1. log p_data(x) - log p_g(x) = -x^2/2 + (x - s)^2/2 = s^2/2 - s*x.
D* = p_data / (p_data + p_g) = 1 / (1 + p_g/p_data) = sigmoid(log p_data - log p_g).

Exercise 2. For theta != 0 the two point masses do not overlap, so
m = (delta_0 + delta_theta)/2 and KL(delta_0 || m) = log(1 / (1/2)) = log 2,
hence JSD = log 2 for every theta != 0 and 0 at theta = 0. W1 = |theta|: one
unit of mass moves a distance |theta|. JSD is constant in theta away from 0,
so its gradient with respect to theta is zero and tells the generator nothing.

Exercise 3. d/dl log(1 - sigmoid(l)) = -sigmoid(l);
d/dl [-log sigmoid(l)] = -(1 - sigmoid(l)). They are equal when
sigmoid(l) = 1/2, that is l = 0, where D cannot tell real from fake.

Exercise 5. With lr = 0.002 the mean b goes to about 3.06 while the spread a
shrinks to about 0: the generator collapses to a point mass at the data mode.
Against a fixed discriminator the generator's best response is to put all its
mass where the discriminator's logit is highest. Because the data are
concentrated, a quadratic discriminator learns a logit that peaks near the data
mean (w2 < 0), so the generator gradient keeps shrinking a. The equilibrium
a = 0.5 (D = 1/2 everywhere) is a saddle point of the game, and alternating
gradient steps are not guaranteed to converge to it. With larger learning rates
(try 0.02) a oscillates instead of settling, the other classic failure.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import sqrtm


def dstar_shifted_gaussians(x, s: float):
    """D*(x) for p_data = N(0,1) and p_g = N(s,1): sigmoid(s^2/2 - s x)."""
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-(s * s / 2 - s * x)))


def point_mass_divergences(theta: float) -> tuple[float, float]:
    """(JSD, W1) between delta_0 and delta_theta."""
    jsd = 0.0 if theta == 0 else math.log(2)
    return jsd, abs(theta)


def generator_logit_grads(logit: float) -> tuple[float, float]:
    """(d/dl of log(1 - sigmoid(l)), d/dl of -log sigmoid(l))."""
    s = 1.0 / (1.0 + math.exp(-logit))
    return -s, -(1.0 - s)


def frechet_distance(mu1, cov1, mu2, cov2) -> float:
    """||mu1 - mu2||^2 + tr(cov1 + cov2 - 2 (cov1 cov2)^(1/2))."""
    mu1, mu2 = np.atleast_1d(mu1).astype(float), np.atleast_1d(mu2).astype(float)
    cov1, cov2 = np.atleast_2d(cov1).astype(float), np.atleast_2d(cov2).astype(float)
    covmean = sqrtm(cov1 @ cov2)
    if np.iscomplexobj(covmean):          # tiny imaginary parts from round-off
        covmean = covmean.real
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(cov1 + cov2 - 2 * covmean))


def train_linear_gan(lr: float = 0.002, steps: int = 4000, seed: int = 0,
                     mu: float = 3.0, sigma: float = 0.5) -> tuple[float, float]:
    """Two-parameter generator a*z + b against a quadratic-logit discriminator."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    a = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    w = torch.zeros(3, requires_grad=True)
    opt_g = torch.optim.Adam([a, b], lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam([w], lr=lr, betas=(0.5, 0.999))

    def logit(x):
        return w[0] + w[1] * x + w[2] * x * x

    for _ in range(steps):
        real = mu + sigma * torch.randn(512, generator=g)
        fake = a * torch.randn(512, generator=g) + b
        ld = F.softplus(-logit(real)).mean() + F.softplus(logit(fake.detach())).mean()
        opt_d.zero_grad()
        ld.backward()
        opt_d.step()
        lg = F.softplus(-logit(a * torch.randn(512, generator=g) + b)).mean()
        opt_g.zero_grad()
        lg.backward()
        opt_g.step()
    return a.item(), b.item()

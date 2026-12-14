"""Reference solutions for the chapter 9.9 exercises.

Exercise 1. f(x) = log x maps x to z, |f'(x)| = 1/x, so
p_X(x) = N(log x; mu, sigma^2) / x for x > 0.

Exercise 2. The Jacobian of an additive coupling (kept coordinates first) is
[[I, 0], [dt/dx_kept, I]]: lower triangular with ones on the diagonal, so its
determinant is 1 and log|det J| = 0. Volume is preserved; only the base
distribution's scale (or a final scaling layer) can change density.

Exercise 3. log p(x) = -1/2 ||A x + c||^2 - D/2 log(2 pi) + log|det A| is the
log-density of N(mu, Sigma) with Sigma = (A^T A)^{-1} and mu = -A^{-1} c. The
Gaussian MLE is the sample mean and the 1/n sample covariance, so any A with
(A^T A)^{-1} = Sigma works; A = L^{-1} with Sigma = L L^T is one choice, and
c = -A mu. The flow is not unique: any rotation Q A gives the same density.

Exercise 4. g(z) = z - 2 tanh(z) is odd, g(0) = 0, g'(0) = 1 - 2 = -1 < 0, and
g(z) -> +inf as z -> +inf, so there is a positive root (about 1.915) and, by
symmetry, a negative one. The derivative 1 - 2 sech^2(z) is zero where
tanh^2(z) = 1/2, i.e. z = +-atanh(1/sqrt 2) = +-0.8814: there the Jacobian is
singular and the map folds.

Exercise 5. E[eps^T J eps] = sum_ij J_ij E[eps_i eps_j] = sum_i J_ii = tr J.
For Rademacher eps, eps_i^2 = 1 exactly, so the diagonal contributes tr J with
no randomness; only the off-diagonal terms add variance.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.optimize import brentq


def lognormal_pdf(x, mu: float = 0.0, sigma: float = 1.0):
    """Density of exp(Z), Z ~ N(mu, sigma^2), from the change of variables."""
    x = np.asarray(x, dtype=float)
    z = np.log(x)
    return np.exp(-0.5 * ((z - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi)) / x


def additive_coupling(x: torch.Tensor, t_fn, mask: torch.Tensor) -> torch.Tensor:
    """NICE layer: y = x + (1 - m) * t(m * x)."""
    return x + (1 - mask) * t_fn(x * mask)


def additive_coupling_inverse(y: torch.Tensor, t_fn, mask: torch.Tensor) -> torch.Tensor:
    return y - (1 - mask) * t_fn(y * mask)


def fit_affine_flow(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form MLE of z = A x + c: A = L^{-1}, c = -A mu, with Sigma = L L^T (1/n covariance)."""
    mu = X.mean(axis=0)
    sigma = np.cov(X.T, bias=True)
    L = np.linalg.cholesky(sigma)
    A = np.linalg.inv(L)
    return A, -A @ mu


def affine_flow_log_prob(X: np.ndarray, A: np.ndarray, c: np.ndarray) -> np.ndarray:
    Z = X @ A.T + c
    d = X.shape[1]
    return -0.5 * (Z ** 2).sum(1) - 0.5 * d * math.log(2 * math.pi) + np.linalg.slogdet(A)[1]


def planar_fold_points() -> tuple[float, float, float]:
    """Three distinct z with z - 2 tanh(z) = 0."""
    g = lambda z: z - 2 * math.tanh(z)   # noqa: E731
    r = brentq(g, 0.5, 5.0)
    return -r, 0.0, r


def exact_trace(fn, x: torch.Tensor) -> torch.Tensor:
    """tr(d fn / d x) per sample, one backward pass per dimension."""
    x = x.detach().requires_grad_(True)
    y = fn(x)
    tr = torch.zeros(x.shape[0], dtype=x.dtype)
    for i in range(x.shape[1]):
        (g,) = torch.autograd.grad(y[:, i].sum(), x, retain_graph=True)
        tr = tr + g[:, i]
    return tr


def hutchinson_trace(fn, x: torch.Tensor, n_probes: int = 1, seed: int = 0) -> torch.Tensor:
    """Unbiased estimate of tr(d fn / d x) per sample: mean over probes of eps^T J eps."""
    gen = torch.Generator().manual_seed(seed)
    x = x.detach().requires_grad_(True)
    y = fn(x)
    est = torch.zeros(x.shape[0], dtype=x.dtype)
    for _ in range(n_probes):
        eps = (torch.randint(0, 2, x.shape, generator=gen) * 2 - 1).to(x.dtype)
        (vjp,) = torch.autograd.grad(y, x, grad_outputs=eps, retain_graph=True)   # eps^T J
        est = est + (vjp * eps).sum(dim=1)
    return est / n_probes

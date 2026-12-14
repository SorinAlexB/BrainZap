"""Autoencoders and variational autoencoders: the Gaussian KL in closed form, the reparameterization
trick, the ELBO on a model where everything is known exactly, and small MLP AE / VAE for 8x8 digits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import integrate
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

LOG2PI = math.log(2 * math.pi)

# ---- KL divergence between Gaussians ------------------------------------------------------------


def gaussian_kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL( N(mu, diag(exp(logvar))) || N(0, I) ), summed over the last dimension, in nats.

    Per dimension: 0.5 * (mu^2 + sigma^2 - 1 - log sigma^2).
    """
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(-1)


def kl_numeric_1d(mu: float, sigma: float) -> float:
    """The same KL for one dimension by numerical integration of q(z) log(q(z)/p(z)) dz."""
    def log_q(z):
        return -0.5 * LOG2PI - math.log(sigma) - 0.5 * ((z - mu) / sigma) ** 2

    def log_p(z):
        return -0.5 * LOG2PI - 0.5 * z * z

    f = lambda z: math.exp(log_q(z)) * (log_q(z) - log_p(z))  # noqa: E731
    lo, hi = mu - 12 * sigma, mu + 12 * sigma
    return integrate.quad(f, lo, hi, epsabs=1e-12, epsrel=1e-12)[0]


def kl_monte_carlo(mu: np.ndarray, logvar: np.ndarray, n: int = 200_000, seed: int = 0) -> float:
    """The same KL as an average of log q(z) - log p(z) over z ~ q, for a diagonal Gaussian q."""
    rng = np.random.default_rng(seed)
    mu, logvar = np.asarray(mu, float), np.asarray(logvar, float)
    z = mu + np.exp(0.5 * logvar) * rng.normal(size=(n, len(mu)))
    log_q = (-0.5 * LOG2PI - 0.5 * logvar - 0.5 * (z - mu) ** 2 / np.exp(logvar)).sum(1)
    log_p = (-0.5 * LOG2PI - 0.5 * z ** 2).sum(1)
    return float((log_q - log_p).mean())


# ---- reparameterization ---------------------------------------------------------------------------


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, eps: torch.Tensor | None = None,
                   gen: torch.Generator | None = None) -> torch.Tensor:
    """z = mu + sigma * eps with eps ~ N(0, I): a sample from N(mu, sigma^2) that is differentiable in mu, sigma."""
    if eps is None:
        eps = torch.randn(mu.shape, generator=gen, dtype=mu.dtype)
    return mu + (0.5 * logvar).exp() * eps


def grad_reparam(mu: float, n: int = 10_000, seed: int = 0) -> np.ndarray:
    """n single-sample estimates of d/dmu E_{z~N(mu,1)}[z^2], by differentiating through z = mu + eps."""
    eps = np.random.default_rng(seed).normal(size=n)
    return 2.0 * (mu + eps)                                    # d/dmu f(mu + eps) with f(z) = z^2


def grad_score(mu: float, n: int = 10_000, seed: int = 0) -> np.ndarray:
    """n single-sample estimates of the same gradient by the score-function (REINFORCE) rule:
    f(z) * d/dmu log N(z; mu, 1) = z^2 * (z - mu)."""
    z = mu + np.random.default_rng(seed).normal(size=n)
    return z ** 2 * (z - mu)


# ---- the ELBO where everything is known: a one-dimensional linear-Gaussian model -----------------


@dataclass
class LinearGaussian:
    """z ~ N(0, 1);  x | z ~ N(a z + b, s^2).  Then p(x) = N(b, a^2 + s^2) and the posterior is Gaussian."""

    a: float = 2.0
    b: float = 1.0
    s: float = 0.5

    def log_px(self, x: float) -> float:
        v = self.a ** 2 + self.s ** 2
        return -0.5 * LOG2PI - 0.5 * math.log(v) - 0.5 * (x - self.b) ** 2 / v

    def posterior(self, x: float) -> tuple[float, float]:
        """Mean and variance of p(z | x)."""
        v = self.a ** 2 + self.s ** 2
        return self.a * (x - self.b) / v, self.s ** 2 / v

    def expected_loglik(self, x: float, m: float, v: float) -> float:
        """E_{z ~ N(m, v)} log p(x | z), exact."""
        return -0.5 * LOG2PI - math.log(self.s) - ((x - self.b - self.a * m) ** 2 + self.a ** 2 * v) / (2 * self.s ** 2)

    def elbo(self, x: float, m: float, v: float) -> float:
        """E_q log p(x | z) - KL(q || p(z)) for q = N(m, v)."""
        kl = 0.5 * (m ** 2 + v - 1.0 - math.log(v))
        return self.expected_loglik(x, m, v) - kl

    def elbo_mc(self, x: float, m: float, v: float, n: int = 200_000, seed: int = 0) -> float:
        """The ELBO as the average of log p(x, z) - log q(z) over z = m + sqrt(v) eps."""
        z = m + math.sqrt(v) * np.random.default_rng(seed).normal(size=n)
        log_joint = (-0.5 * LOG2PI - 0.5 * z ** 2) + (-0.5 * LOG2PI - math.log(self.s) - 0.5 * ((x - self.a * z - self.b) / self.s) ** 2)
        log_q = -0.5 * LOG2PI - 0.5 * math.log(v) - 0.5 * (z - m) ** 2 / v
        return float((log_joint - log_q).mean())

    def kl_to_posterior(self, x: float, m: float, v: float) -> float:
        """KL( N(m, v) || p(z | x) ), the gap between log p(x) and the ELBO."""
        pm, pv = self.posterior(x)
        return 0.5 * (math.log(pv / v) + (v + (m - pm) ** 2) / pv - 1.0)


# ---- data -----------------------------------------------------------------------------------------


def digits_data(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """load_digits with pixels scaled to [0, 1]: (X_train, y_train, X_test, y_test), 30% stratified test."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    return Xtr, ytr, Xte, yte


def pca_recon_mse(X_train: np.ndarray, X_test: np.ndarray, k: int) -> float:
    """Per-pixel test MSE when projecting onto the top-k principal directions of the training data."""
    mean = X_train.mean(0)
    _, _, Vt = np.linalg.svd(X_train - mean, full_matrices=False)
    V = Vt[:k].T
    recon = (X_test - mean) @ V @ V.T + mean
    return float(((X_test - recon) ** 2).mean())


# ---- models ---------------------------------------------------------------------------------------


class Autoencoder(nn.Module):
    """x -> k-dimensional code -> reconstruction. `hidden=0` gives a purely linear autoencoder."""

    def __init__(self, in_dim: int = 64, k: int = 8, hidden: int = 64) -> None:
        super().__init__()
        if hidden:
            self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, k))
            self.dec = nn.Sequential(nn.Linear(k, hidden), nn.ReLU(), nn.Linear(hidden, in_dim))
        else:
            self.enc, self.dec = nn.Linear(in_dim, k), nn.Linear(k, in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))


class VAE(nn.Module):
    """Encoder gives (mu, log sigma^2) of q(z | x); decoder gives the mean of a Gaussian p(x | z)."""

    def __init__(self, in_dim: int = 64, k: int = 8, hidden: int = 64) -> None:
        super().__init__()
        self.k = k
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, k)
        self.logvar = nn.Linear(hidden, k)
        self.dec = nn.Sequential(nn.Linear(k, hidden), nn.ReLU(), nn.Linear(hidden, in_dim))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def forward(self, x: torch.Tensor, gen: torch.Generator | None = None):
        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar, gen=gen)
        return self.dec(z), mu, logvar


def negative_elbo(x: torch.Tensor, x_hat: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
                  sigma: float = 0.25, beta: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-example loss for a Gaussian decoder with fixed standard deviation `sigma`.

    Returns (loss, recon, kl) with recon = -log p(x | z) = |x - x_hat|^2 / (2 sigma^2) + (D/2) log(2 pi sigma^2)
    and kl = KL(q(z | x) || N(0, I)). With beta = 1, loss = recon + kl is exactly -ELBO.
    """
    D = x.shape[-1]
    recon = (x - x_hat).pow(2).sum(-1) / (2 * sigma ** 2) + 0.5 * D * math.log(2 * math.pi * sigma ** 2)
    kl = gaussian_kl(mu, logvar)
    return recon + beta * kl, recon, kl


def train_autoencoder(X: np.ndarray, k: int = 8, hidden: int = 64, epochs: int = 150, lr: float = 3e-3,
                      seed: int = 0) -> Autoencoder:
    """Minimize the mean squared reconstruction error with Adam and minibatches of 64."""
    torch.manual_seed(seed)
    model = Autoencoder(X.shape[1], k, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(X)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt), generator=gen).split(64):
            loss = F.mse_loss(model(Xt[idx]), Xt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def train_vae(X: np.ndarray, k: int = 8, hidden: int = 64, epochs: int = 150, lr: float = 3e-3,
              sigma: float = 0.25, beta: float = 1.0, seed: int = 0) -> tuple[VAE, list[tuple[float, float, float]]]:
    """Minimize the mean negative ELBO. Returns the model and per-epoch (loss, recon, kl) averages."""
    torch.manual_seed(seed)
    model = VAE(X.shape[1], k, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(X)
    history = []
    for _ in range(epochs):
        tot = np.zeros(3)
        for idx in torch.randperm(len(Xt), generator=gen).split(64):
            x = Xt[idx]
            x_hat, mu, logvar = model(x, gen)
            loss, recon, kl = negative_elbo(x, x_hat, mu, logvar, sigma, beta)
            opt.zero_grad()
            loss.mean().backward()
            opt.step()
            tot += np.array([loss.sum().item(), recon.sum().item(), kl.sum().item()])
        history.append(tuple(tot / len(Xt)))
    return model, history


@torch.no_grad()
def kl_per_dimension(model: VAE, X: np.ndarray) -> np.ndarray:
    """Average over X of the KL contribution of each latent dimension (nats); near 0 means the dimension is unused."""
    mu, logvar = model.encode(torch.as_tensor(X))
    return (0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)).mean(0).numpy()


@torch.no_grad()
def sample_prior(model: VAE, n: int, seed: int = 0) -> np.ndarray:
    """Decode n draws z ~ N(0, I)."""
    gen = torch.Generator().manual_seed(seed)
    return model.dec(torch.randn(n, model.k, generator=gen)).numpy()

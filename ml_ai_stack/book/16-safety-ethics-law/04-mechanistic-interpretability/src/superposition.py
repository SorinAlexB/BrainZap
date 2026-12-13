"""Toy model of superposition (after Elhage et al., 2022) and a sparse
autoencoder (Bricken et al., 2023; Cunningham et al., 2023) that recovers its
features. n sparse features are squeezed into m < n hidden dimensions."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def sparse_features(rng: np.random.Generator, batch: int, n: int, sparsity: float) -> torch.Tensor:
    """Each feature is 0 with probability `sparsity`, else uniform on [0, 1]."""
    active = rng.random((batch, n)) >= sparsity
    return torch.tensor(active * rng.random((batch, n)), dtype=torch.float32)


class ToySuperposition(nn.Module):
    """x -> h = x W^T (m dims) -> relu(h W + b). W has shape (m, n); column i is
    the direction that feature i is written to."""

    def __init__(self, n: int, m: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(torch.randn(m, n, generator=g) * 0.3)
        self.b = nn.Parameter(torch.zeros(n))

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.hidden(x) @ self.W + self.b)


def train_toy(n: int, m: int, sparsity: float, steps: int = 3000, batch: int = 512,
              lr: float = 5e-3, seed: int = 0) -> ToySuperposition:
    rng = np.random.default_rng(seed)
    model = ToySuperposition(n, m, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        x = sparse_features(rng, batch, n, sparsity)
        loss = ((model(x) - x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def reconstruction_loss(model: ToySuperposition, sparsity: float, n_samples: int = 20000,
                        seed: int = 99) -> float:
    x = sparse_features(np.random.default_rng(seed), n_samples, model.W.shape[1], sparsity)
    return float(((model(x) - x) ** 2).mean())


def keep_top_features_loss(n: int, m: int, sparsity: float) -> float:
    """Loss of the best 'no superposition' scheme: store m features exactly and,
    for the other n - m, output their mean through the bias. A dropped feature has
    mean (1 - s) / 2 and E[x^2] = (1 - s) / 3, so its error is its variance,
    (1 - s) / 3 - ((1 - s) / 2) ** 2. Loss is averaged over all n features."""
    p = 1 - sparsity
    return (n - m) / n * (p / 3 - (p / 2) ** 2)


def represented_features(model: ToySuperposition, threshold: float = 0.9) -> int:
    """Number of features whose written direction has norm above `threshold`."""
    return int((model.W.detach().norm(dim=0) > threshold).sum())


class SparseAutoencoder(nn.Module):
    """f = relu(W_enc (x - b_dec) + b_enc);  x_hat = W_dec f + b_dec, with every
    decoder column held at unit norm."""

    def __init__(self, d_in: int, d_dict: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W_enc = nn.Parameter(torch.randn(d_dict, d_in, generator=g) * 0.3)
        self.b_enc = nn.Parameter(torch.zeros(d_dict))
        self.W_dec = nn.Parameter(torch.randn(d_in, d_dict, generator=g) * 0.3)
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return f @ self.W_dec.T + self.b_dec, f


def train_sae(acts: torch.Tensor, d_dict: int, l1: float, steps: int = 3000, batch: int = 512,
              lr: float = 3e-3, seed: int = 0) -> SparseAutoencoder:
    """Minimise  mean ||x - x_hat||^2 (summed over dims)  +  l1 * mean sum_j |f_j|."""
    torch.manual_seed(seed)
    sae = SparseAutoencoder(acts.shape[1], d_dict, seed)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    for _ in range(steps):
        x = acts[torch.randint(0, len(acts), (batch,))]
        x_hat, f = sae(x)
        loss = ((x - x_hat) ** 2).sum(dim=1).mean() + l1 * f.abs().sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder()
    return sae


@torch.no_grad()
def feature_recovery(true_dirs: torch.Tensor, sae: SparseAutoencoder) -> torch.Tensor:
    """For each true direction (columns of `true_dirs`, shape (d, n)) the largest
    cosine similarity to any decoder column. Returns n values in [-1, 1]."""
    t = true_dirs / true_dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
    d = sae.W_dec / sae.W_dec.norm(dim=0, keepdim=True).clamp_min(1e-8)
    return (t.T @ d).max(dim=1).values

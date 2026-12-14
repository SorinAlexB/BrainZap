"""Autoencoder variants (chapter 9.7): tied weights, greedy layer-wise pretraining, unsupervised pretraining for a
classifier with few labels, a convolutional autoencoder, denoising, and a KL sparsity penalty."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------- tied weights

class TiedAutoencoder(nn.Module):
    """64 -> hidden (ReLU) -> 64 where the decoder weight is the TRANSPOSE of the encoder weight: one Parameter,
    used twice. Only the two bias vectors are separate."""

    def __init__(self, in_dim: int = 64, hidden: int = 32, tied: bool = True) -> None:
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden)
        self.tied = tied
        if tied:
            self.dec_bias = nn.Parameter(torch.zeros(in_dim))
        else:
            self.dec = nn.Linear(hidden, in_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.enc(x))

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        if self.tied:
            return F.linear(h, self.enc.weight.t(), self.dec_bias)       # (hidden, in).T = (in, hidden)
        return self.dec(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def fit_reconstruction(model: nn.Module, X: np.ndarray, epochs: int = 60, lr: float = 3e-3, seed: int = 0,
                       corrupt=None, forward=None) -> nn.Module:
    """Minimize the squared reconstruction error of `model(x)` against the CLEAN x with Adam, batches of 64.
    `corrupt(x, gen)` (optional) corrupts the input first (denoising); `forward` overrides the call (for sparsity)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.as_tensor(X)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt), generator=gen).split(64):
            x = Xt[idx]
            xin = corrupt(x, gen) if corrupt is not None else x
            loss = F.mse_loss(model(xin), x) if forward is None else forward(model, xin, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


# ---------------------------------------------------------------- greedy layer-wise training and pretraining

def greedy_stack(X: np.ndarray, sizes=(64, 32, 16), epochs: int = 60, seed: int = 0) -> nn.Sequential:
    """Train an autoencoder for sizes[0] -> sizes[1], freeze it, train the next one on its codes, and so on.
    Returns the stacked encoder as nn.Sequential(Linear, ReLU, Linear, ReLU, ...) (not frozen)."""
    layers: list[nn.Module] = []
    codes = torch.as_tensor(X)
    for a, b in zip(sizes[:-1], sizes[1:]):
        ae = TiedAutoencoder(a, b, tied=False)
        fit_reconstruction(ae, codes.numpy(), epochs=epochs, seed=seed)
        for p in ae.parameters():
            p.requires_grad_(False)                       # frozen: the next layer trains on its codes
        with torch.no_grad():
            codes = ae.encode(codes)
        layers += [ae.enc, nn.ReLU()]
    stack = nn.Sequential(*layers)
    for p in stack.parameters():
        p.requires_grad_(True)
    return stack


def train_classifier(encoder: nn.Module, X: np.ndarray, y: np.ndarray, n_classes: int = 10, epochs: int = 100,
                     lr: float = 3e-3, weight_decay: float = 1e-3, seed: int = 0, train_encoder: bool = True) -> nn.Module:
    """Encoder + linear head on labelled data (full batch Adam). Returns the whole classifier."""
    torch.manual_seed(seed)
    with torch.no_grad():
        d = encoder(torch.zeros(1, X.shape[1])).shape[1]
    model = nn.Sequential(encoder, nn.Linear(d, n_classes))
    params = list(model.parameters()) if train_encoder else list(model[1].parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y)
    for _ in range(epochs):
        loss = F.cross_entropy(model(Xt), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def accuracy(model: nn.Module, X: np.ndarray, y: np.ndarray) -> float:
    with torch.no_grad():
        return float((model(torch.as_tensor(X)).argmax(1).numpy() == y).mean())


def labelled_subset(y: np.ndarray, per_class: int, seed: int = 0) -> np.ndarray:
    """per_class random indices of each class."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(y == c), per_class, replace=False) for c in np.unique(y)])


# ---------------------------------------------------------------- convolutional autoencoder

class ConvAutoencoder(nn.Module):
    """8x8 images (B, 1, 8, 8): Conv2d stride 2 twice (8 -> 4 -> 2), ConvTranspose2d stride 2 twice (2 -> 4 -> 8)."""

    def __init__(self, c1: int = 8, c2: int = 16) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, c1, 3, stride=2, padding=1), nn.ReLU(),
                                 nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.ReLU())
        self.dec = nn.Sequential(nn.ConvTranspose2d(c2, c1, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
                                 nn.ConvTranspose2d(c1, 1, 3, stride=2, padding=1, output_padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))


def conv_out(size: int, kernel: int, stride: int, padding: int) -> int:
    """Output length of Conv2d: floor((size + 2 padding - kernel) / stride) + 1."""
    return (size + 2 * padding - kernel) // stride + 1


def conv_transpose_out(size: int, kernel: int, stride: int, padding: int, output_padding: int = 0) -> int:
    """Output length of ConvTranspose2d: (size - 1) stride - 2 padding + kernel + output_padding."""
    return (size - 1) * stride - 2 * padding + kernel + output_padding


def fit_conv(model: ConvAutoencoder, X: np.ndarray, epochs: int = 60, lr: float = 3e-3, seed: int = 0) -> ConvAutoencoder:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.as_tensor(X).view(-1, 1, 8, 8)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt), generator=gen).split(64):
            loss = F.mse_loss(model(Xt[idx]), Xt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


# ---------------------------------------------------------------- denoising

def gaussian_noise(x: torch.Tensor, gen: torch.Generator, sigma: float = 0.3) -> torch.Tensor:
    return x + sigma * torch.randn(x.shape, generator=gen)


def dropout_noise(x: torch.Tensor, gen: torch.Generator, p: float = 0.3) -> torch.Tensor:
    """Set each pixel to 0 with probability p (no rescaling: the clean target is unchanged)."""
    return x * (torch.rand(x.shape, generator=gen) >= p).to(x.dtype)


# ---------------------------------------------------------------- KL sparsity

def bernoulli_kl(rho: float, rho_hat: torch.Tensor) -> torch.Tensor:
    """KL(Bernoulli(rho) || Bernoulli(rho_hat)) per unit: rho log(rho/rho_hat) + (1-rho) log((1-rho)/(1-rho_hat))."""
    rho_hat = rho_hat.clamp(1e-6, 1 - 1e-6)
    return rho * torch.log(rho / rho_hat) + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat))


class SparseAutoencoder(nn.Module):
    """64 -> hidden sigmoid units -> 64. The sparsity penalty pushes each unit's mean activation to rho."""

    def __init__(self, in_dim: int = 64, hidden: int = 64) -> None:
        super().__init__()
        self.enc, self.dec = nn.Linear(in_dim, hidden), nn.Linear(hidden, in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(torch.sigmoid(self.enc(x)))

    def activations(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.enc(x))


def sparse_loss(model: SparseAutoencoder, xin: torch.Tensor, x: torch.Tensor, rho: float = 0.05, weight: float = 0.1):
    h = model.activations(xin)
    return F.mse_loss(model.dec(h), x) + weight * bernoulli_kl(rho, h.mean(0)).sum()

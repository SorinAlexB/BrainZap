"""Discrete latent variables (chapter 9.7): Gumbel-max and Gumbel-softmax sampling, the straight-through
estimator, and a tiny VQ-VAE on digit patches."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------- Gumbel

def sample_gumbel(shape, gen: torch.Generator | None = None) -> torch.Tensor:
    """Standard Gumbel noise: -log(-log U), U uniform on (0, 1)."""
    u = torch.rand(shape, generator=gen).clamp(1e-10, 1 - 1e-10)
    return -torch.log(-torch.log(u))


def gumbel_max(logits: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Sample a category with probabilities softmax(logits): argmax(logits + Gumbel noise). Shape (..., K) -> (...)."""
    return (logits + sample_gumbel(logits.shape, gen)).argmax(-1)


def gumbel_softmax(logits: torch.Tensor, tau: float, hard: bool = False, gen: torch.Generator | None = None) -> torch.Tensor:
    """Relaxed one-hot sample softmax((logits + Gumbel noise) / tau). With hard=True the forward value is the exact one-hot
    of the argmax while the gradient is that of the soft sample (the straight-through estimator)."""
    y = F.softmax((logits + sample_gumbel(logits.shape, gen)) / tau, dim=-1)
    if not hard:
        return y
    one_hot = F.one_hot(y.argmax(-1), y.shape[-1]).to(y.dtype)
    return one_hot + (y - y.detach())


# ---------------------------------------------------------------- vector quantization

class VectorQuantizer(nn.Module):
    """Codebook of K vectors of dimension D. Each input vector is replaced by its nearest codebook entry.

    loss = ||sg(z) - e||^2  (moves the code towards the encoder output)  +  beta ||z - sg(e)||^2  (commitment: keeps the
    encoder output near its code), where sg is stop-gradient. The returned quantized vector uses the straight-through
    estimator: z + (e - z).detach(), so the forward value is e and the gradient w.r.t. z is the identity.
    """

    def __init__(self, n_codes: int, dim: int, beta: float = 0.25) -> None:
        super().__init__()
        self.codebook = nn.Embedding(n_codes, dim)
        self.codebook.weight.data.uniform_(-1.0 / n_codes, 1.0 / n_codes)
        self.beta = beta

    def forward(self, z: torch.Tensor):
        flat = z.reshape(-1, z.shape[-1])
        d2 = (flat ** 2).sum(1, keepdim=True) - 2 * flat @ self.codebook.weight.T + (self.codebook.weight ** 2).sum(1)
        idx = d2.argmin(1)
        e = self.codebook(idx).view_as(z)
        loss = F.mse_loss(e, z.detach()) + self.beta * F.mse_loss(z, e.detach())
        quantized = z + (e - z).detach()
        return quantized, loss, idx.view(z.shape[:-1])


def split_quadrants(X: torch.Tensor) -> torch.Tensor:
    """(B, 64) images -> (B, 4, 16): the four 4x4 quadrants, row-major."""
    B = X.shape[0]
    return X.view(B, 2, 4, 2, 4).permute(0, 1, 3, 2, 4).reshape(B, 4, 16)


def join_quadrants(P: torch.Tensor) -> torch.Tensor:
    B = P.shape[0]
    return P.view(B, 2, 2, 4, 4).permute(0, 1, 3, 2, 4).reshape(B, 64)


class TinyVQVAE(nn.Module):
    """Each of the four 4x4 quadrants of a digit becomes ONE discrete token: encoder 16 -> D, quantize against K codes,
    decoder D -> 16. An image is therefore four integers in [0, K)."""

    def __init__(self, n_codes: int = 16, dim: int = 8, hidden: int = 64, beta: float = 0.25) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(16, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        self.vq = VectorQuantizer(n_codes, dim, beta)
        self.dec = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 16))

    def forward(self, x: torch.Tensor):
        z = self.enc(split_quadrants(x))
        q, vq_loss, idx = self.vq(z)
        return join_quadrants(self.dec(q)), vq_loss, idx

    def decode_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        return join_quadrants(self.dec(self.vq.codebook(idx)))


def train_vqvae(X: np.ndarray, n_codes: int = 16, dim: int = 8, epochs: int = 150, lr: float = 3e-3, seed: int = 0,
                dead_code_reset: bool = True) -> TinyVQVAE:
    """Minimize reconstruction MSE + codebook + commitment loss. With dead_code_reset, codes unused during an epoch are
    reset to a random current encoder output (the usual remedy for codebook collapse)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TinyVQVAE(n_codes, dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.as_tensor(X)
    for epoch in range(epochs):
        used = torch.zeros(n_codes, dtype=torch.bool)
        for idx_b in torch.randperm(len(Xt), generator=gen).split(64):
            x = Xt[idx_b]
            x_hat, vq_loss, idx = model(x)
            loss = F.mse_loss(x_hat, x) + vq_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            used[idx.flatten().unique()] = True
        if dead_code_reset and epoch < epochs * 2 // 3 and not bool(used.all()):
            with torch.no_grad():
                z = model.enc(split_quadrants(Xt)).reshape(-1, dim)
                dead = (~used).nonzero().flatten()
                pick = torch.randint(0, len(z), (len(dead),), generator=gen)
                model.vq.codebook.weight[dead] = z[pick]
    return model


@torch.no_grad()
def codebook_usage(model: TinyVQVAE, X: np.ndarray) -> tuple[int, float, np.ndarray]:
    """(number of distinct codes used, perplexity exp(entropy of code frequencies), counts per code)."""
    _, _, idx = model(torch.as_tensor(X))
    counts = np.bincount(idx.flatten().numpy(), minlength=model.vq.codebook.num_embeddings)
    p = counts / counts.sum()
    nz = p[p > 0]
    return int((counts > 0).sum()), float(np.exp(-(nz * np.log(nz)).sum())), counts

"""Solutions to the exercises of chapter 10.13."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, same: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    """Hadsell et al.: pull genuine pairs together (d^2) and push impostor pairs apart until they are at least
    `margin` away (max(0, margin - d)^2). Embeddings are normalised first."""
    d = (F.normalize(z1, dim=1) - F.normalize(z2, dim=1)).norm(dim=1)
    return torch.where(same, d ** 2, F.relu(margin - d) ** 2).mean()


def open_set_far(pair_far: float, n_enrolled: int) -> float:
    """If each comparison falsely accepts independently with probability p, a stranger searched against N
    people is accepted with probability 1 - (1 - p)^N. With p = 1% and N = 25 that is about 22%."""
    return 1 - (1 - pair_far) ** n_enrolled


def pair_far_for(open_far: float, n_enrolled: int) -> float:
    """The per-comparison FAR needed so that a 1:N search has false-alarm rate open_far."""
    return 1 - (1 - open_far) ** (1 / n_enrolled)


def recall_at_k_curve(z: np.ndarray, y: np.ndarray, ks=(1, 2, 5, 10)) -> dict[int, float]:
    """Recall@k for several k, each image querying all the others."""
    s = z @ z.T
    np.fill_diagonal(s, -np.inf)
    rel = y[np.argsort(-s, axis=1)] == y[:, None]
    return {k: float(rel[:, :k].any(1).mean()) for k in ks}


def ahash(img: np.ndarray, size: int = 8) -> np.ndarray:
    """Average hash: block-average to size x size and compare each block with the mean. Simpler than dHash,
    and more sensitive to gradients of brightness across the image."""
    h, w = img.shape
    small = img[: h - h % size, : w - w % size].reshape(size, h // size, size, w // size).mean((1, 3))
    return (small > small.mean()).ravel()


def k_reciprocal(s: np.ndarray, i: int, k: int) -> np.ndarray:
    """The k-reciprocal neighbours of item i: those j in i's top k (excluding i) that also have i in their
    own top k. Re-ranking methods use them to discard neighbours that are close only one way."""
    order = np.argsort(-s, axis=1)
    top = [list(o[o != r][:k]) for r, o in enumerate(order)]
    return np.array([j for j in top[i] if i in top[j]])

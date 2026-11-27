"""Embeddings and representation learning: lookup tables, learned entity embeddings,
probing a representation, and a small contrastive (SimCLR-style) encoder for 8x8 digits.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn

# ---- embedding = one-hot times a matrix --------------------------------------------------------


def one_hot(ids: np.ndarray, n: int) -> np.ndarray:
    """(m,) integer ids -> (m, n) matrix with a single 1 per row."""
    out = np.zeros((len(ids), n))
    out[np.arange(len(ids)), ids] = 1.0
    return out


def embed_lookup(ids: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Row lookup table[ids]: the same numbers as one_hot(ids) @ table, without the multiplications."""
    return table[ids]


def embed_lookup_grad(ids: np.ndarray, grad_out: np.ndarray, n: int) -> np.ndarray:
    """Gradient of a loss w.r.t. the table, given dL/d(output rows). Rows never looked up get 0.

    Since out = one_hot(ids) @ table, dL/dtable = one_hot(ids)^T @ grad_out: each looked-up row
    receives the sum of the gradients of all positions that used it.
    """
    grad = np.zeros((n, grad_out.shape[1]))
    np.add.at(grad, ids, grad_out)
    return grad


# ---- similarity and neighbours ------------------------------------------------------------------


def cosine_matrix(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    """Pairwise cosine similarities between the rows of A and the rows of B (default B = A)."""
    B = A if B is None else B
    An = A / np.linalg.norm(A, axis=1, keepdims=True)
    Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
    return An @ Bn.T


def nearest(E: np.ndarray, i: int, k: int = 1) -> list[int]:
    """Indices of the k rows of E most cosine-similar to row i, excluding i itself."""
    sims = cosine_matrix(E[i : i + 1], E)[0]
    sims[i] = -np.inf
    return [int(j) for j in np.argsort(-sims, kind="stable")[:k]]


# ---- entity embeddings: days of the week --------------------------------------------------------

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def day_profiles() -> np.ndarray:
    """(7, 24) mean hourly demand: weekdays peak at 8h and 18h, weekends have one broad midday peak."""
    h = np.arange(24)
    bump = lambda c, w: np.exp(-0.5 * ((h - c) / w) ** 2)  # noqa: E731
    rows = []
    for d in range(5):                                           # small differences between weekdays
        rows.append(1.0 + (2.0 + 0.1 * d) * bump(8, 1.5) + (2.0 - 0.1 * d) * bump(18, 2.0))
    rows.append(1.0 + 2.5 * bump(13, 3.5))                       # Saturday
    rows.append(0.8 + 2.0 * bump(14, 3.5))                       # Sunday: like Saturday, quieter
    return np.array(rows)


def day_dataset(weeks: int = 52, noise: float = 0.3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(day ids (7*weeks,), hourly demand (7*weeks, 24)) = the day's profile plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    ids = np.tile(np.arange(7), weeks)
    return ids, day_profiles()[ids] + noise * rng.normal(size=(len(ids), 24))


class DayModel(nn.Module):
    """day id -> d-dimensional embedding -> linear layer -> 24 hourly predictions."""

    def __init__(self, dim: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(7, dim)
        self.out = nn.Linear(dim, 24)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.out(self.emb(ids))


def train_day_model(dim: int = 2, steps: int = 1500, lr: float = 0.05, seed: int = 0) -> tuple[DayModel, float]:
    """Full-batch Adam on mean squared error. Returns (model, final training MSE)."""
    ids, Y = day_dataset()
    torch.manual_seed(seed)
    model = DayModel(dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ids_t, Y_t = torch.tensor(ids), torch.tensor(Y, dtype=torch.float32)
    for _ in range(steps):
        loss = F.mse_loss(model(ids_t), Y_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, F.mse_loss(model(ids_t), Y_t).item()


def rank_r_mse(Y: np.ndarray, ids: np.ndarray, r: int) -> float:
    """Smallest MSE any embedding(dim r) + linear model can reach on (ids, Y), via the SVD.

    The best prediction for a day is a row of a matrix M = 1 b^T + E W^T of rank <= r around its mean.
    With equally many samples per day, the optimum is b = column means of the day-mean matrix and
    E W^T = its best rank-r approximation (Eckart-Young), so the loss splits into noise + residual.
    """
    n = ids.max() + 1
    means = np.stack([Y[ids == d].mean(0) for d in range(n)])
    centered = means - means.mean(0)
    U, s, Vt = np.linalg.svd(centered, full_matrices=False)
    fit = means.mean(0) + (U[:, :r] * s[:r]) @ Vt[:r]
    return float(((Y - fit[ids]) ** 2).mean())


# ---- representations of digits -----------------------------------------------------------------


def digits_split(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """load_digits scaled to [0, 1]: (X_pool, y_pool, X_test, y_test), 30% stratified test set."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    X_pool, X_test, y_pool, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    return X_pool, y_pool, X_test, y_test


def make_encoder(seed: int = 0, out_dim: int = 32) -> nn.Sequential:
    """64 pixels -> 128 ReLU units -> out_dim features."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, out_dim))


def encode(encoder: nn.Module, X: np.ndarray) -> np.ndarray:
    """Features of each row of X under encoder, as a NumPy array."""
    with torch.no_grad():
        return encoder(torch.as_tensor(X, dtype=torch.float32)).numpy()


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random view of (B, 64) digit images: shift by up to 1 pixel, rescale ink by 0.7-1.3, add noise."""
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen)
    dy = torch.randint(0, 3, (B,), generator=gen)
    rows = torch.arange(8)
    out = img[torch.arange(B)[:, None, None], (dy[:, None] + rows)[:, :, None], (dx[:, None] + rows)[:, None, :]]
    out = out * (0.7 + 0.6 * torch.rand(B, 1, 1, generator=gen)) + 0.1 * torch.randn(B, 8, 8, generator=gen)
    return out.reshape(B, 64)


def shift_images(X: np.ndarray, dx: int = 1, dy: int = 0) -> np.ndarray:
    """Move (n, 64) 8x8 images dx pixels right and dy pixels down, filling the gap with 0 (no ink)."""
    img = X.reshape(-1, 8, 8)
    out = np.zeros_like(img)
    out[:, max(dy, 0) : 8 + min(dy, 0), max(dx, 0) : 8 + min(dx, 0)] = \
        img[:, max(-dy, 0) : 8 + min(-dy, 0), max(-dx, 0) : 8 + min(-dx, 0)]
    return out.reshape(-1, 64)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.2) -> torch.Tensor:
    """SimCLR's contrastive loss for B positive pairs (z1[i], z2[i]); the other 2B - 2 vectors are negatives.

    Each of the 2B vectors is classified, by softmax over cosine similarity / tau, against the other 2B - 1.
    """
    B = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sims = z @ z.T / tau
    sims = sims.masked_fill(torch.eye(2 * B, dtype=torch.bool), float("-inf"))   # never match yourself
    targets = torch.cat([torch.arange(B, 2 * B), torch.arange(B)])
    return F.cross_entropy(sims, targets)


def train_contrastive(X: np.ndarray, epochs: int = 100, batch: int = 128, tau: float = 0.2, lr: float = 1e-3,
                      seed: int = 0) -> tuple[nn.Sequential, list[float]]:
    """Self-supervised training on unlabeled images: encoder + small projection head, NT-Xent loss.

    Returns the encoder (the head is thrown away) and the mean loss of each epoch.
    """
    enc = make_encoder(seed)
    head = nn.Sequential(nn.ReLU(), nn.Linear(32, 32))
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    history = []
    for _ in range(epochs):
        total, count = 0.0, 0
        for idx in torch.randperm(len(Xt), generator=gen).split(batch):
            if len(idx) < 2:
                continue
            x = Xt[idx]
            loss = nt_xent(head(enc(augment(x, gen))), head(enc(augment(x, gen))), tau)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, count = total + loss.item() * len(idx), count + len(idx)
        history.append(total / count)
    return enc, history


def train_supervised(X: np.ndarray, y: np.ndarray, n_classes: int, epochs: int = 30, lr: float = 1e-3,
                     seed: int = 0) -> nn.Sequential:
    """Encoder + linear classifier trained with cross-entropy; returns the encoder only."""
    enc = make_encoder(seed)
    head = nn.Sequential(nn.ReLU(), nn.Linear(32, n_classes))
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt), generator=gen).split(64):
            loss = F.cross_entropy(head(enc(Xt[idx])), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return enc


def few_labels(y: np.ndarray, k: int, classes=None) -> np.ndarray:
    """Indices of the first k examples of each class (in data order)."""
    classes = np.unique(y) if classes is None else classes
    return np.concatenate([np.flatnonzero(y == c)[:k] for c in classes])


def linear_probe(F_train: np.ndarray, y_train: np.ndarray, F_test: np.ndarray, y_test: np.ndarray) -> float:
    """Accuracy of a logistic regression trained on frozen features: how linearly readable the labels are."""
    clf = LogisticRegression(max_iter=5000).fit(F_train, y_train)
    return float(clf.score(F_test, y_test))

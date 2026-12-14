"""Hashed Feature, Embeddings and Feature Cross extras (chapter 15.15): collisions, skew, bucket count, bits, dimension, crosses."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

import hashlib


def stable_hash(value: str, buckets: int) -> int:
    """Deterministic, portable hash of a string into [0, buckets) (BLAKE2b, same answer in every process)."""
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % buckets


def any_collision_prob(n: int, buckets: int) -> float:
    """Chance that at least two of n values share a bucket: 1 - prod_{i<n} (1 - i / B) (the birthday problem)."""
    i = np.arange(n)
    return float(1.0 - np.prod(1.0 - i / buckets))


def simulate_any_collision(n: int, buckets: int, trials: int = 2000, seed: int = 0) -> float:
    """Monte Carlo estimate of the same probability, with uniform independent buckets."""
    rng = np.random.default_rng(seed)
    hits = sum(len(set(rng.integers(0, buckets, n).tolist())) < n for _ in range(trials))
    return hits / trials


def salted_bucket(value: str, buckets: int, salt: int) -> int:
    return stable_hash(f"{salt}:{value}", buckets)


def find_colliding_salt(a: str, b: str, c: str, buckets: int = 2) -> int:
    """Smallest salt for which a and b share a bucket and c has a different one (to build a skew example)."""
    s = 0
    while not (salted_bucket(a, buckets, s) == salted_bucket(b, buckets, s) != salted_bucket(c, buckets, s)):
        s += 1
    return s


def cross_fitted_rate(values: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Per-value mean of y, computed for each row from the other folds only (target encoding without leakage)."""
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, len(y))
    out = np.full(len(y), y.mean(), dtype=float)
    for f in range(folds):
        tr, te = fold != f, fold == f
        sums, counts = {}, {}
        for v, t in zip(values[tr], y[tr]):
            sums[v] = sums.get(v, 0.0) + t
            counts[v] = counts.get(v, 0) + 1
        for i in np.flatnonzero(te):
            v = values[i]
            if v in counts:
                out[i] = (sums[v] + y[tr].mean()) / (counts[v] + 1)        # one pseudo-row at the global mean
    return out


def zipf_categories(n_values: int, n_rows: int, seed: int = 0):
    """A long-tailed categorical column: value k has weight 1/(k+1)^0.8; each value has its own click rate."""
    rng = np.random.default_rng(seed)
    w = 1.0 / np.arange(1, n_values + 1) ** 0.8
    ids = rng.choice(n_values, n_rows, p=w / w.sum())
    rates = np.clip(np.random.default_rng(99).beta(1.0, 4.0, n_values) * 1.5, 0.01, 0.9)
    y = (rng.random(n_rows) < rates[ids]).astype(int)
    return np.array([f"v{i}" for i in ids]), y


def hash_bits(value: str, n_bits: int = 64) -> np.ndarray:
    """The first n_bits bits of the hash, as a 0/1 vector (the encoding that the chapter warns against)."""
    h = int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(), "big")
    return np.array([(h >> k) & 1 for k in range(n_bits)], dtype=float)


def int64_abs_demo() -> tuple[int, int, int]:
    """(np.abs of the smallest int64 stays negative, modulo-then-abs is safe, Python int does not overflow)."""
    m = np.int64(-2**63)
    with np.errstate(all="ignore"):
        wrapped = int(np.abs(m))
    return wrapped, int(np.abs(m % np.int64(1000))), abs(-2**63) % 1000


def make_rank2_demand(n_rows: int, seed: int, n_out: int = 5):
    """Demand for `n_out` products in every (day, hour) cell: cell effect = two latent factors times a fixed loading
    matrix, so the 168 x n_out table of cell effects has rank 2. Rows are noisy samples from random cells."""
    rng = np.random.default_rng(seed)
    d, h = np.meshgrid(np.arange(7), np.arange(24), indexing="ij")
    f1 = np.sin(2 * np.pi * h.ravel() / 24) + 0.5 * (d.ravel() >= 5)
    f2 = np.cos(2 * np.pi * h.ravel() / 12) * (1 + 0.3 * d.ravel() / 6)
    loadings = np.random.default_rng(5).normal(size=(2, n_out))
    table = np.c_[f1, f2] @ loadings                      # 168 x n_out
    cell = rng.integers(0, 168, n_rows)
    return cell, table[cell] + rng.normal(0, 1.0, (n_rows, n_out)), table


def fit_cross_embedding(cell, y, d: int = 2, epochs: int = 600, seed: int = 0, weight_decay: float = 0.0) -> nn.Module:
    """Embedding of the crossed (day, hour) id followed by one shared linear readout to all outputs."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Embedding(168, d), nn.Linear(d, y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), 0.03, weight_decay=weight_decay)
    C, Y = torch.tensor(cell), torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.mse_loss(net(C), Y).backward()
        opt.step()
    return net


def one_hot_cross_estimate(cell, y, n_cells: int = 168, ridge: float = 0.0) -> np.ndarray:
    """Least squares on the one-hot cross is the per-cell mean of each output (shrunk toward 0 by `ridge` pseudo-rows).
    A cell with no training rows gets 0, the minimum-norm answer."""
    sums = np.zeros((n_cells, y.shape[1]))
    counts = np.zeros(n_cells)
    np.add.at(sums, cell, y)
    np.add.at(counts, cell, 1)
    return np.where(counts[:, None] > 0, sums / np.maximum(counts[:, None] + ridge, 1e-12), 0.0)


def fit_factorization(users, items, ratings, n_users: int, n_items: int, d: int, epochs: int = 400, seed: int = 0,
                      weight_decay: float = 1e-3) -> nn.Module:
    """Dot product of a user embedding and an item embedding of size d, trained with squared error."""
    torch.manual_seed(seed)

    class MF(nn.Module):
        def __init__(self):
            super().__init__()
            self.u, self.v = nn.Embedding(n_users, d), nn.Embedding(n_items, d)
            nn.init.normal_(self.u.weight, std=0.3)
            nn.init.normal_(self.v.weight, std=0.3)

        def forward(self, u, i):
            return (self.u(u) * self.v(i)).sum(-1)

    net = MF()
    opt = torch.optim.Adam(net.parameters(), 0.03, weight_decay=weight_decay)
    U, I, R = torch.tensor(users), torch.tensor(items), torch.tensor(ratings, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.mse_loss(net(U, I), R).backward()
        opt.step()
    return net

"""Data representation patterns: Hashed Feature, Embeddings, Feature Cross (chapter 15.15)."""
from __future__ import annotations

import hashlib

import numpy as np


def stable_hash(value: str, buckets: int) -> int:
    """Deterministic, portable hash of a string into [0, buckets).

    Python's built-in hash() is salted per process, so it is useless here: training
    and serving would disagree. A fixed algorithm (BLAKE2b) gives the same answer everywhere.
    """
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % buckets


def expected_collision_fraction(n_values: int, buckets: int) -> float:
    """Chance that a given value shares its bucket with at least one other of n_values: 1 - (1 - 1/B)^(n-1)."""
    return 1.0 - (1.0 - 1.0 / buckets) ** (n_values - 1)


def measured_collision_fraction(values: list[str], buckets: int) -> float:
    """Fraction of the distinct values whose bucket is shared with another value."""
    values = list(dict.fromkeys(values))
    counts = np.bincount([stable_hash(v, buckets) for v in values], minlength=buckets)
    return float(np.mean([counts[stable_hash(v, buckets)] > 1 for v in values]))


def one_hot_matmul(ids: np.ndarray, table: np.ndarray) -> np.ndarray:
    """One-hot encode `ids` and multiply by `table` (vocab x dim)."""
    one_hot = np.eye(table.shape[0])[ids]
    return one_hot @ table


def cooccurrence_embeddings(baskets: list[list[int]], n_items: int, dim: int) -> np.ndarray:
    """Item embeddings from co-occurrence: SVD of log(1 + C), keeping `dim` components.

    C[i, j] counts the baskets containing both i and j. Items that appear together
    end up close in the low-dimensional space (a simple cousin of word2vec).
    """
    C = np.zeros((n_items, n_items))
    for b in baskets:
        for i in b:
            for j in b:
                if i != j:
                    C[i, j] += 1
    U, S, _ = np.linalg.svd(np.log1p(C))
    return U[:, :dim] * np.sqrt(S[:dim])


def cosine_matrix(E: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity of the rows of E."""
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    return En @ En.T


def bucketize(x: np.ndarray, edges: list[float]) -> np.ndarray:
    """Index of the bucket of each x: 0 for x < edges[0], len(edges) for x >= edges[-1]."""
    return np.digitize(x, edges)


def feature_cross(a: np.ndarray, n_a: int, b: np.ndarray, n_b: int) -> np.ndarray:
    """One-hot of the cross of two categorical features: n_a * n_b columns, one per combination."""
    idx = a * n_b + b
    return np.eye(n_a * n_b)[idx]


def hashed_cross(a: np.ndarray, b: np.ndarray, buckets: int) -> np.ndarray:
    """Cross two categorical features and hash the pair into a fixed number of columns."""
    idx = np.array([stable_hash(f"{x}|{y}", buckets) for x, y in zip(a, b)])
    return np.eye(buckets)[idx]

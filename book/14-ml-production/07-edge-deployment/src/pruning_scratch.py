"""Magnitude pruning, structured pruning and sparse-storage arithmetic (chapter 14.7)."""
from __future__ import annotations

import numpy as np


def sparsity(W: np.ndarray) -> float:
    return float((W == 0).mean())


def magnitude_mask(W: np.ndarray, sparsity_target: float) -> np.ndarray:
    """Boolean mask keeping the largest-magnitude (1 - sparsity_target) share of entries.

    Exactly round(sparsity_target * W.size) entries are removed (ties broken by position),
    so the achieved sparsity equals the target up to rounding.
    """
    n_prune = int(round(sparsity_target * W.size))
    mask = np.ones(W.size, dtype=bool)
    if n_prune > 0:
        order = np.argsort(np.abs(W).ravel(), kind="stable")
        mask[order[:n_prune]] = False
    return mask.reshape(W.shape)


def global_magnitude_masks(weights: list[np.ndarray], sparsity_target: float) -> list[np.ndarray]:
    """One magnitude ranking across all matrices, so layers with small weights lose more."""
    flat = np.concatenate([np.abs(w).ravel() for w in weights])
    n_prune = int(round(sparsity_target * flat.size))
    keep = np.ones(flat.size, dtype=bool)
    if n_prune > 0:
        keep[np.argsort(flat, kind="stable")[:n_prune]] = False
    masks, i = [], 0
    for w in weights:
        masks.append(keep[i:i + w.size].reshape(w.shape))
        i += w.size
    return masks


def prune_hidden_units(W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, keep_fraction: float):
    """Structured pruning of a hidden layer: drop whole units with the smallest incoming-weight norm.

    W1: (hidden, in), b1: (hidden,), W2: (out, hidden). The result is a smaller dense network,
    so it needs fewer FLOPs and bytes on ordinary hardware.
    """
    h = W1.shape[0]
    k = max(1, int(round(keep_fraction * h)))
    norms = np.linalg.norm(W1, axis=1)
    keep = np.sort(np.argsort(-norms, kind="stable")[:k])
    return W1[keep], b1[keep], W2[:, keep], keep


def dense_bytes(rows: int, cols: int, value_bytes: int) -> int:
    return rows * cols * value_bytes


def csr_bytes(rows: int, nnz: int, value_bytes: int, index_bytes: int = 4) -> int:
    """CSR storage: nnz values, nnz column indices, rows + 1 row pointers."""
    return nnz * (value_bytes + index_bytes) + (rows + 1) * index_bytes


def breakeven_density(value_bytes: int, index_bytes: int = 4) -> float:
    """Density below which CSR is smaller than dense (ignoring the row pointers)."""
    return value_bytes / (value_bytes + index_bytes)

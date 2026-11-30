"""Chapter 6.14: colour quantization and label propagation with k-means."""
from __future__ import annotations

import numpy as np

from clustering_scratch import kmeans, pairwise_sq_dists


def make_toy_image(size: int = 64, seed: int = 0) -> np.ndarray:
    """A synthetic RGB picture with floats in [0, 1]: a sky gradient, a sun, two green hills and mild noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
    img = np.zeros((size, size, 3))
    img[..., 0] = 0.35 + 0.25 * yy
    img[..., 1] = 0.55 + 0.25 * yy
    img[..., 2] = 0.95 - 0.15 * yy                               # sky, lighter near the horizon
    sun = (xx - 0.75) ** 2 + (yy - 0.25) ** 2 < 0.01
    img[sun] = [1.0, 0.85, 0.2]
    hill1 = yy > 0.65 + 0.15 * np.sin(3 * xx)
    hill2 = yy > 0.8 + 0.1 * np.cos(5 * xx)
    img[hill1] = [0.15, 0.55, 0.2]
    img[hill2] = [0.05, 0.35, 0.1]
    return np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)


def quantize_colors(image: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, float]:
    """Replace every pixel by the nearest of k colours chosen by k-means. Returns (image, mean squared error)."""
    pixels = image.reshape(-1, image.shape[-1])
    centers, labels, _ = kmeans(pixels, k, n_init=3, seed=seed)
    out = centers[labels].reshape(image.shape)
    return out, float(np.mean((out - image) ** 2))


def representative_indices(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """For each center, the index of the data point nearest to it."""
    return np.argmin(pairwise_sq_dists(X, centers), axis=0)


def closest_fraction(X: np.ndarray, labels: np.ndarray, centers: np.ndarray, frac: float) -> np.ndarray:
    """Boolean mask: within every cluster, keep the `frac` of points nearest its center."""
    own = np.sqrt(((X - centers[labels]) ** 2).sum(axis=1))
    keep = np.zeros(len(X), dtype=bool)
    for c in range(len(centers)):
        idx = np.where(labels == c)[0]
        if len(idx):
            keep[idx[own[idx] <= np.quantile(own[idx], frac)]] = True
    return keep


def least_confident(proba: np.ndarray, m: int) -> np.ndarray:
    """Indices of the m rows whose top predicted probability is lowest (the ones to ask a human about)."""
    return np.argsort(proba.max(axis=1), kind="stable")[:m]

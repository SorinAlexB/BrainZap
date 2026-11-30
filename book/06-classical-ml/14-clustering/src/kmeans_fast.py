"""Chapter 6.14: mini-batch k-means and Elkan's accelerated k-means, written from scratch."""
from __future__ import annotations

import numpy as np

from clustering_scratch import inertia, pairwise_sq_dists


def minibatch_kmeans(X: np.ndarray, init_centers: np.ndarray, batch_size: int = 1024, n_steps: int = 100,
                     seed: int = 0):
    """Sculley's mini-batch k-means.

    Each step draws a random batch, assigns its points to the nearest centers, and moves each center
    toward each of its batch points by a step 1 / (points that center has absorbed so far): the center
    becomes the running mean of everything it has absorbed. Returns (centers, labels for all of X, inertia).
    """
    X = np.asarray(X, float)
    centers = np.array(init_centers, dtype=float)
    counts = np.zeros(len(centers))
    rng = np.random.default_rng(seed)
    for _ in range(n_steps):
        batch = X[rng.integers(0, len(X), batch_size)]
        assign = np.argmin(pairwise_sq_dists(batch, centers), axis=1)
        for x, c in zip(batch, assign):
            counts[c] += 1
            centers[c] += (x - centers[c]) / counts[c]
    labels = np.argmin(pairwise_sq_dists(X, centers), axis=1)
    return centers, labels, inertia(X, centers, labels)


def lloyd_counting(X: np.ndarray, init_centers: np.ndarray, max_iter: int = 300):
    """Plain Lloyd, also counting point-to-center distance computations (n * k per assignment step)."""
    X = np.asarray(X, float)
    centers = np.array(init_centers, dtype=float)
    n, k = len(X), len(centers)
    labels, n_dist = None, 0
    for it in range(1, max_iter + 1):
        new = np.argmin(pairwise_sq_dists(X, centers), axis=1)
        n_dist += n * k
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if np.any(labels == j):
                centers[j] = X[labels == j].mean(axis=0)
    return centers, labels, n_dist, it


def elkan(X: np.ndarray, init_centers: np.ndarray, max_iter: int = 300):
    """Elkan's exact k-means: the same result as Lloyd, with fewer point-to-center distances.

    Triangle inequality d(c, c') <= d(x, c) + d(x, c') gives two ways to skip a distance:
      * if d(x, c) <= d(c, c') / 2, then c' cannot be closer to x than its current center c;
      * if an upper bound u(x) on d(x, c) is below a lower bound l(x, c') on d(x, c'), skip c'.
    Bounds are kept between iterations and loosened by how far each center moved.
    Returns (centers, labels, number of point-to-center distances computed, iterations).
    """
    X = np.asarray(X, float)
    centers = np.array(init_centers, dtype=float)
    n, k = len(X), len(centers)
    n_dist = n * k
    lower = np.sqrt(pairwise_sq_dists(X, centers))            # exact distances at the start
    labels = lower.argmin(axis=1)
    upper = lower[np.arange(n), labels].copy()
    for it in range(1, max_iter + 1):
        if it > 1:
            cc = np.sqrt(pairwise_sq_dists(centers, centers))
            half = cc / 2
            np.fill_diagonal(cc, np.inf)
            s = cc.min(axis=1) / 2
            new_labels = labels.copy()
            for i in range(n):
                c = labels[i]
                if upper[i] <= s[c]:
                    continue
                fresh = False                                  # is upper[i] the exact distance yet?
                for c2 in range(k):
                    if c2 == c or upper[i] <= lower[i, c2] or upper[i] <= half[c, c2]:
                        continue
                    if not fresh:
                        upper[i] = lower[i, c] = np.linalg.norm(X[i] - centers[c])
                        n_dist += 1
                        fresh = True
                        if upper[i] <= lower[i, c2] or upper[i] <= half[c, c2]:
                            continue
                    d = np.linalg.norm(X[i] - centers[c2])
                    n_dist += 1
                    lower[i, c2] = d
                    if d < upper[i]:
                        c, upper[i] = c2, d
                new_labels[i] = c
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
        new_centers = centers.copy()
        for j in range(k):
            if np.any(labels == j):
                new_centers[j] = X[labels == j].mean(axis=0)
        move = np.linalg.norm(new_centers - centers, axis=1)
        lower = np.maximum(lower - move[None, :], 0.0)
        upper = upper + move[labels]
        centers = new_centers
    return centers, labels, n_dist, it

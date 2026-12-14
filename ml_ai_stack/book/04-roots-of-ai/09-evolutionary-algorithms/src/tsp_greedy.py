"""Greedy construction, random restarts and 2-opt for the travelling salesman problem (chapter 4.9, Step 7).

A tour is a list of city indices visiting each city once; its length includes the edge back to
the start. `D` is the matrix of pairwise distances.
"""
from __future__ import annotations

from itertools import permutations

import numpy as np


def random_cities(n: int, seed: int) -> np.ndarray:
    """n points uniform in the unit square."""
    return np.random.default_rng(seed).random((n, 2))


def distance_matrix(points: np.ndarray) -> np.ndarray:
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


def tour_length(D: np.ndarray, tour: list[int]) -> float:
    t = np.asarray(tour)
    return float(D[t, np.roll(t, -1)].sum())


def nearest_neighbour_tour(D: np.ndarray, start: int) -> list[int]:
    """From `start`, always walk to the nearest city not yet visited."""
    n = len(D)
    tour, left = [start], set(range(n)) - {start}
    while left:
        here = tour[-1]
        nxt = min(left, key=lambda c: (D[here, c], c))
        tour.append(nxt)
        left.remove(nxt)
    return tour


def restarts_nn(D: np.ndarray, k: int, seed: int, improve: bool = False) -> tuple[list[int], float]:
    """Nearest-neighbour from k random start cities; return the shortest tour and its length.

    The start cities are the first k of one fixed random sequence per seed, so asking for more
    restarts can only add candidates: the best length never increases with k. With `improve`,
    every candidate is polished by 2-opt before the lengths are compared.
    """
    starts = np.random.default_rng(seed).integers(len(D), size=k)
    tours = [nearest_neighbour_tour(D, int(s)) for s in starts]
    if improve:
        tours = [two_opt(D, t) for t in tours]
    best = min(tours, key=lambda t: tour_length(D, t))
    return best, tour_length(D, best)


def two_opt(D: np.ndarray, tour: list[int]) -> list[int]:
    """Local search: reverse a stretch of the tour whenever that shortens it; repeat until none does.

    Reversing tour[i+1..j] replaces edges (a,b) and (c,d) by (a,c) and (b,d).
    """
    t = list(tour)
    n = len(t)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                a, b = t[i], t[i + 1]
                c, d = t[j], t[(j + 1) % n]
                if a == d:
                    continue
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-12:
                    t[i + 1:j + 1] = reversed(t[i + 1:j + 1])
                    improved = True
    return t


def brute_force_optimum(D: np.ndarray) -> float:
    """Shortest tour length by trying every order of cities 1..n-1 after city 0: (n-1)! tours."""
    n = len(D)
    perms = np.array(list(permutations(range(1, n))), dtype=np.int64)
    zeros = np.zeros((len(perms), 1), dtype=np.int64)
    full = np.hstack([zeros, perms, zeros])
    lengths = D[full[:, :-1], full[:, 1:]].sum(axis=1)
    return float(lengths.min())

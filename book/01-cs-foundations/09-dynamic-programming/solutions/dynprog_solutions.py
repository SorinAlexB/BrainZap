"""Reference solutions for the chapter 1.9 exercises.

Exercise 1. P[r][c] = 0 if the cell is blocked, else P[r-1][c] + P[r][c-1]
(paths arrive from above or from the left), with P[0][0] = 1 if open.

Exercise 2. best[i] = max value using the first i elements:
best[i] = max(best[i-1], best[i-2] + xs[i-1]) (skip element i-1, or take it and
skip its left neighbour). Only the last two values are needed.

Exercise 4. With w going downwards, best[w - weight] still holds the value from
before this item was considered, so the item is used at most once. Going
upwards, best[w - weight] may already include the same item, so it can be
added again: that is exactly the unbounded-knapsack recurrence.

Exercise 5. Cost: T steps x N states x N predecessors = O(T N^2), versus
O(N^T) paths for brute force. Log space turns products of many small
probabilities (which underflow, chapter 1.7) into sums.
"""
from __future__ import annotations

import bisect
from typing import Sequence

import numpy as np


def grid_paths(grid: list[str]) -> int:
    """Number of right/down paths from top-left to bottom-right avoiding '#'."""
    if not grid or grid[0][0] == "#":
        return 0
    rows, cols = len(grid), len(grid[0])
    row = [0] * cols                      # P for the previous row, updated in place
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == "#":
                row[c] = 0
            elif r == 0 and c == 0:
                row[c] = 1
            else:
                row[c] = row[c] + (row[c - 1] if c > 0 else 0)   # from above + from left
    return row[-1]


def max_nonadjacent_sum(xs: Sequence[float]) -> float:
    """Best sum of a subset with no two adjacent elements, O(n) time, O(1) memory."""
    prev2, prev1 = 0, 0                   # best[i-2], best[i-1]
    for x in xs:
        prev2, prev1 = prev1, max(prev1, prev2 + x)
    return prev1


def lis_length(xs: Sequence) -> int:
    """Length of a longest strictly increasing subsequence, O(n^2)."""
    L = []
    for i, x in enumerate(xs):
        L.append(1 + max((L[j] for j in range(i) if xs[j] < x), default=0))
    return max(L, default=0)


def lis_length_fast(xs: Sequence) -> int:
    """Same in O(n log n): tails[k] is the smallest tail of an increasing run of length k+1."""
    tails: list = []
    for x in xs:
        k = bisect.bisect_left(tails, x)
        if k == len(tails):
            tails.append(x)
        else:
            tails[k] = x
    return len(tails)


def knapsack_1d(weights: Sequence[int], values: Sequence[float], capacity: int,
                unbounded: bool = False) -> float:
    """0/1 knapsack with one array (w downwards); unbounded=True loops w upwards."""
    best = [0.0] * (capacity + 1)
    for wi, vi in zip(weights, values):
        order = range(wi, capacity + 1) if unbounded else range(capacity, wi - 1, -1)
        for w in order:
            best[w] = max(best[w], best[w - wi] + vi)
    return best[capacity]


def viterbi(pi: np.ndarray, A: np.ndarray, B: np.ndarray, obs: Sequence[int]) -> tuple[float, list[int]]:
    """Most likely hidden-state path of an HMM, in log space. O(T N^2)."""
    with np.errstate(divide="ignore"):    # log(0) = -inf is fine here
        lp, lA, lB = np.log(pi), np.log(A), np.log(B)
    T, N = len(obs), len(pi)
    delta = lp + lB[:, obs[0]]
    back = np.zeros((T, N), dtype=int)
    for t in range(1, T):
        scores = delta[:, None] + lA          # scores[i, j]: come from i, go to j
        back[t] = scores.argmax(axis=0)
        delta = scores.max(axis=0) + lB[:, obs[t]]
    path = [int(delta.argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return float(delta.max()), path[::-1]

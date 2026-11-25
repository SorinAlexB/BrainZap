"""Dynamic programming from scratch, for chapter 1.9."""
from __future__ import annotations

from typing import Sequence


def fib_naive(n: int, counter: list[int] | None = None) -> int:
    """Plain recursion. `counter[0]` counts calls, to show the exponential blow-up."""
    if counter is not None:
        counter[0] += 1
    if n < 2:
        return n
    return fib_naive(n - 1, counter) + fib_naive(n - 2, counter)


def fib_memo(n: int, memo: dict[int, int] | None = None) -> int:
    """Top-down DP: recursion plus a cache of solved subproblems."""
    if memo is None:
        memo = {}
    if n < 2:
        return n
    if n not in memo:
        memo[n] = fib_memo(n - 1, memo) + fib_memo(n - 2, memo)
    return memo[n]


def fib_table(n: int) -> int:
    """Bottom-up DP: fill subproblems from small to large, keeping only the last two."""
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def min_coins(coins: Sequence[int], amount: int) -> int | None:
    """Fewest coins summing to `amount` (unlimited supply of each), or None if impossible.

    best[a] = 1 + min over coins c <= a of best[a - c].   O(amount * len(coins)).
    """
    INF = amount + 1
    best = [0] + [INF] * amount
    for a in range(1, amount + 1):
        for c in coins:
            if c <= a and best[a - c] + 1 < best[a]:
                best[a] = best[a - c] + 1
    return None if best[amount] == INF else best[amount]


def count_change(coins: Sequence[int], amount: int) -> int:
    """Number of multisets of coins summing to `amount`.

    Looping over coins in the outer loop counts each combination once
    (order of coins does not matter).
    """
    ways = [1] + [0] * amount
    for c in coins:
        for a in range(c, amount + 1):
            ways[a] += ways[a - c]
    return ways[amount]


def lcs_table(x: Sequence, y: Sequence) -> list[list[int]]:
    """L[i][j] = length of a longest common subsequence of x[:i] and y[:j]."""
    m, n = len(x), len(y)
    L = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                L[i][j] = L[i - 1][j - 1] + 1
            else:
                L[i][j] = max(L[i - 1][j], L[i][j - 1])
    return L


def lcs(x: Sequence, y: Sequence) -> list:
    """One longest common subsequence, recovered by walking the table backwards."""
    L = lcs_table(x, y)
    i, j, out = len(x), len(y), []
    while i > 0 and j > 0:
        if x[i - 1] == y[j - 1]:
            out.append(x[i - 1])
            i, j = i - 1, j - 1
        elif L[i - 1][j] >= L[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance: fewest insertions, deletions and substitutions turning a into b.

    D[i][j] = min(D[i-1][j] + 1, D[i][j-1] + 1, D[i-1][j-1] + (a[i-1] != b[j-1])).
    Only the previous row is kept: O(len(a) * len(b)) time, O(len(b)) memory.
    """
    prev = list(range(len(b) + 1))           # D[0][j] = j insertions
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)             # D[i][0] = i deletions
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1,                            # delete a[i-1]
                         cur[j - 1] + 1,                         # insert b[j-1]
                         prev[j - 1] + (a[i - 1] != b[j - 1]))   # substitute or match
        prev = cur
    return prev[-1]


def edit_script(a: Sequence, b: Sequence) -> list[str]:
    """The operations of one optimal alignment, e.g. ['keep k', 'sub i->e', ...]."""
    m, n = len(a), len(b)
    D = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        D[i][0] = i
    for j in range(n + 1):
        D[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1,
                          D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    ops, i, j = [], m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(f"keep {a[i - 1]}" if a[i - 1] == b[j - 1] else f"sub {a[i - 1]}->{b[j - 1]}")
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(f"del {a[i - 1]}")
            i -= 1
        else:
            ops.append(f"ins {b[j - 1]}")
            j -= 1
    return ops[::-1]


def knapsack(weights: Sequence[int], values: Sequence[float], capacity: int) -> tuple[float, list[int]]:
    """0/1 knapsack: best total value with total weight <= capacity, and the chosen item indices.

    V[i][w] = best value using the first i items with capacity w:
    V[i][w] = max(V[i-1][w], V[i-1][w - weight_i] + value_i).   O(n * capacity).
    """
    n = len(weights)
    V = [[0.0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        wi, vi = weights[i - 1], values[i - 1]
        for w in range(capacity + 1):
            V[i][w] = V[i - 1][w]
            if wi <= w and V[i - 1][w - wi] + vi > V[i][w]:
                V[i][w] = V[i - 1][w - wi] + vi
    chosen, w = [], capacity
    for i in range(n, 0, -1):
        if V[i][w] != V[i - 1][w]:           # item i-1 was taken
            chosen.append(i - 1)
            w -= weights[i - 1]
    return V[n][capacity], chosen[::-1]

import itertools
import math
import random
from functools import cache

import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

from dynprog import (count_change, edit_distance, edit_script, fib_memo, fib_naive, fib_table,
                     knapsack, lcs, lcs_table, min_coins)
from dynprog_solutions import (grid_paths, knapsack_1d, lis_length, lis_length_fast,
                               max_nonadjacent_sum, viterbi)


def test_fibonacci_versions_agree():
    for n in range(25):
        calls = [0]
        assert fib_naive(n, calls) == fib_memo(n) == fib_table(n)
        assert calls[0] == 2 * fib_table(n + 1) - 1
    assert fib_table(100) == 354224848179261915075


def brute_min_coins(coins, amount):
    @cache
    def go(a):
        if a == 0:
            return 0
        opts = [go(a - c) for c in coins if c <= a]
        opts = [o for o in opts if o is not None]
        return 1 + min(opts) if opts else None
    return go(amount)


def test_coin_change():
    rng = random.Random(0)
    for _ in range(100):
        coins = sorted(set(rng.randint(1, 12) for _ in range(rng.randint(1, 4))))
        amount = rng.randint(0, 60)
        assert min_coins(coins, amount) == brute_min_coins(tuple(coins), amount)
    assert count_change([1, 2, 5], 5) == 4
    assert count_change([1, 5, 10, 25, 50], 100) == 292
    assert count_change([2], 3) == 0 and count_change([3], 0) == 1


def test_lcs_against_brute_force():
    rng = random.Random(1)
    for _ in range(60):
        x = "".join(rng.choice("AB C") for _ in range(rng.randint(0, 8)))
        y = "".join(rng.choice("AB C") for _ in range(rng.randint(0, 8)))
        sub = lcs(x, y)
        assert len(sub) == lcs_table(x, y)[-1][-1]
        is_subseq = lambda s, t: (it := iter(t)) and all(ch in it for ch in s)
        assert is_subseq(sub, x) and is_subseq(sub, y)
        best = max((k for k in range(len(x) + 1)
                    for c in itertools.combinations(x, k) if is_subseq(c, y)), default=0)
        assert len(sub) == best


def brute_edit(a, b):
    @cache
    def go(i, j):
        if i == 0 or j == 0:
            return i + j
        return min(go(i - 1, j) + 1, go(i, j - 1) + 1, go(i - 1, j - 1) + (a[i - 1] != b[j - 1]))
    return go(len(a), len(b))


def bfs_edit_distances(a, alphabet="abc", max_len=4):
    """True edit distances from a to every string of length <= max_len, by breadth-first search."""
    dist, frontier = {a: 0}, [a]
    while frontier:
        nxt = []
        for s in frontier:
            neighbours = [s[:i] + s[i + 1:] for i in range(len(s))]
            neighbours += [s[:i] + ch + s[i:] for i in range(len(s) + 1) for ch in alphabet]
            neighbours += [s[:i] + ch + s[i + 1:] for i in range(len(s)) for ch in alphabet]
            for t in neighbours:
                if len(t) <= max_len and t not in dist:
                    dist[t] = dist[s] + 1
                    nxt.append(t)
        frontier = nxt
    return dist


def test_edit_distance_against_breadth_first_search():
    # An optimal script can be reordered (substitutions, deletions, then insertions)
    # so that it never leaves length <= max(len(a), len(b)): a cap of 4 is enough here.
    words = ["".join(w) for k in range(5) for w in itertools.product("abc", repeat=k)]
    for a in words[::7]:
        dist = bfs_edit_distances(a)
        for b in words:
            assert edit_distance(a, b) == dist[b]


def test_edit_distance_textbook_pairs():
    assert edit_distance("intention", "execution") == 5
    assert edit_distance("flaw", "lawn") == 2
    assert edit_distance("sunday", "saturday") == 3
    assert edit_distance("kitten", "sitting") == 3


def test_edit_distance_and_script():
    rng = random.Random(2)
    for _ in range(100):
        a = "".join(rng.choice("abc") for _ in range(rng.randint(0, 9)))
        b = "".join(rng.choice("abc") for _ in range(rng.randint(0, 9)))
        d = edit_distance(a, b)
        assert d == brute_edit(a, b) == edit_distance(b, a)
        ops = edit_script(a, b)
        assert sum(not op.startswith("keep") for op in ops) == d
        # applying the script to a must give b
        out, i = [], 0
        for op in ops:
            kind, arg = op.split(" ", 1)
            if kind == "keep":
                out.append(a[i]); i += 1
            elif kind == "sub":
                out.append(arg.split("->")[1]); i += 1
            elif kind == "del":
                i += 1
            else:
                out.append(arg)
        assert "".join(out) == b
    assert edit_distance("kitten", "sitting") == 3


def test_knapsack_matches_milp_and_brute_force():
    rng = random.Random(3)
    for _ in range(30):
        n = rng.randint(1, 8)
        w = [rng.randint(1, 10) for _ in range(n)]
        v = [float(rng.randint(1, 20)) for _ in range(n)]
        cap = rng.randint(0, 25)
        best, chosen = knapsack(w, v, cap)
        assert sum(w[i] for i in chosen) <= cap and sum(v[i] for i in chosen) == best
        brute = max(sum(v[i] for i in s) for k in range(n + 1)
                    for s in itertools.combinations(range(n), k) if sum(w[i] for i in s) <= cap)
        assert best == brute == knapsack_1d(w, v, cap)
    res = milp(c=-np.array([1, 4, 5, 7]), constraints=LinearConstraint(np.array([[1, 3, 4, 5]]), -np.inf, 7),
               integrality=np.ones(4), bounds=Bounds(0, 1))
    assert -res.fun == knapsack([1, 3, 4, 5], [1, 4, 5, 7], 7)[0]


def test_grid_paths():
    for r in range(1, 6):
        for c in range(1, 6):
            assert grid_paths(["." * c] * r) == math.comb(r + c - 2, r - 1)
    assert grid_paths(["..", "#."]) == 1
    assert grid_paths([".#", "#."]) == 0
    assert grid_paths(["#."]) == 0


def test_max_nonadjacent_sum():
    rng = random.Random(4)
    for _ in range(100):
        xs = [rng.randint(0, 20) for _ in range(rng.randint(0, 10))]
        brute = 0
        for k in range(len(xs) + 1):
            for s in itertools.combinations(range(len(xs)), k):
                if all(b - a > 1 for a, b in zip(s, s[1:])):
                    brute = max(brute, sum(xs[i] for i in s))
        assert max_nonadjacent_sum(xs) == brute


def test_lis():
    rng = random.Random(5)
    for _ in range(100):
        xs = [rng.randint(0, 10) for _ in range(rng.randint(0, 10))]
        brute = max((k for k in range(len(xs) + 1) for c in itertools.combinations(xs, k)
                     if all(a < b for a, b in zip(c, c[1:]))), default=0)
        assert lis_length(xs) == lis_length_fast(xs) == brute


def test_unbounded_knapsack_upwards():
    # one item of weight 2, value 3, capacity 7: 0/1 gives 3, unbounded gives 3 * 3 = 9
    assert knapsack_1d([2], [3.0], 7) == 3.0
    assert knapsack_1d([2], [3.0], 7, unbounded=True) == 9.0


def test_viterbi_matches_brute_force():
    pi = np.array([0.6, 0.4])                       # states: 0 = rainy, 1 = sunny
    A = np.array([[0.7, 0.3], [0.4, 0.6]])
    B = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])  # obs: 0 walk, 1 shop, 2 clean
    rng = np.random.default_rng(6)
    for T in range(1, 8):
        obs = rng.integers(0, 3, T).tolist()
        best_lp, best_path = -np.inf, None
        for path in itertools.product(range(2), repeat=T):
            lp = np.log(pi[path[0]]) + np.log(B[path[0], obs[0]])
            for t in range(1, T):
                lp += np.log(A[path[t - 1], path[t]]) + np.log(B[path[t], obs[t]])
            if lp > best_lp:
                best_lp, best_path = lp, list(path)
        lp, path = viterbi(pi, A, B, obs)
        assert lp == pytest.approx(best_lp) and path == best_path

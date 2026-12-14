"""Reference solutions for the chapter 4.9 exercises.

Exercise 1 (schema by hand). For H = 1*0**1 over n = 6 bits: order o = 3 (positions
1, 3, 6 are fixed) and defining length delta = 6 - 1 = 5. With p_c = 0.7 and
p_m = 0.01 the survival factor is 1 - 0.7 * 5/5 - 3 * 0.01 = 0.27. A schema is
fragile under crossover when its defining length is close to n - 1.

Exercise 2 (tournament by hand). N = 5, k = 2: the best individual wins when at least
one of the two draws is the best: 1 - (4/5)^2 = 0.36, compared with 0.2 in a uniform draw.

Exercise 5 (rank-based shaping). Replacing f-values by their ranks makes the
estimator invariant to any increasing transformation of f, and robust to outliers:
one huge f-value no longer dominates the weighted average.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def schema_order(schema: str) -> int:
    return sum(c != "*" for c in schema)


def schema_defining_length(schema: str) -> int:
    fixed = [i for i, c in enumerate(schema) if c != "*"]
    return fixed[-1] - fixed[0] if fixed else 0


def schema_survival_factor(schema: str, p_c: float, p_m: float) -> float:
    """1 - p_c * delta / (n - 1) - o * p_m: the factor in Holland's schema theorem."""
    n = len(schema)
    return 1 - p_c * schema_defining_length(schema) / (n - 1) - schema_order(schema) * p_m


def tournament_win_prob(n: int, k: int, rank: int) -> float:
    """Probability that the individual of the given rank (1 = best) wins a size-k tournament."""
    return ((n - rank + 1) / n) ** k - ((n - rank) / n) ** k


# ---- Exercise 3: a permutation GA for the travelling salesman problem ----

def tour_length(tour, dist: np.ndarray) -> float:
    return float(sum(dist[tour[i], tour[(i + 1) % len(tour)]] for i in range(len(tour))))


def brute_force_tsp(dist: np.ndarray) -> float:
    n = len(dist)
    return min(tour_length((0, *p), dist) for p in itertools.permutations(range(1, n)))


def order_crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """OX: copy a slice from parent a, fill the rest in the order cities appear in b."""
    n = len(a)
    i, j = sorted(rng.choice(n, size=2, replace=False))
    child = -np.ones(n, dtype=int)
    child[i:j + 1] = a[i:j + 1]
    rest = [c for c in b if c not in set(a[i:j + 1])]
    child[child < 0] = rest
    return child


def swap_mutation(tour: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    t = tour.copy()
    i, j = rng.choice(len(t), size=2, replace=False)
    t[i], t[j] = t[j], t[i]
    return t


def tsp_ga(dist: np.ndarray, pop_size: int = 60, generations: int = 150,
           rng: np.random.Generator | None = None) -> tuple[np.ndarray, float]:
    rng = rng or np.random.default_rng(0)
    n = len(dist)
    pop = [rng.permutation(n) for _ in range(pop_size)]
    for _ in range(generations):
        lengths = np.array([tour_length(t, dist) for t in pop])
        order = np.argsort(lengths)
        new = [pop[order[0]].copy()]                           # elitism
        while len(new) < pop_size:
            contenders = rng.integers(0, pop_size, size=(2, 3))
            a, b = (pop[c[np.argmin(lengths[c])]] for c in contenders)
            child = order_crossover(a, b, rng)
            if rng.random() < 0.3:
                child = swap_mutation(child, rng)
            new.append(child)
        pop = new
    lengths = np.array([tour_length(t, dist) for t in pop])
    k = int(lengths.argmin())
    return pop[k], float(lengths[k])


# ---- Exercise 4: running time of the (1+1)-EA on OneMax ----

def one_plus_one_ea_onemax(n: int, rng: np.random.Generator, max_evals: int = 10_000_000) -> int:
    """Evaluations until all bits are one; mutation flips each bit with probability 1/n."""
    x = rng.integers(0, 2, n)
    fx, evals = int(x.sum()), 1
    while fx < n and evals < max_evals:
        y = np.where(rng.random(n) < 1 / n, 1 - x, x)
        fy = int(y.sum())
        evals += 1
        if fy >= fx:
            x, fx = y, fy
    return evals


def onemax_scaling(sizes=(25, 50, 100, 200), runs: int = 20, seed: int = 0) -> list[tuple[int, float, float]]:
    """(n, mean evaluations, mean evaluations / (n ln n))."""
    rng = np.random.default_rng(seed)
    out = []
    for n in sizes:
        mean = float(np.mean([one_plus_one_ea_onemax(n, rng) for _ in range(runs)]))
        out.append((n, mean, mean / (n * math.log(n))))
    return out


# ---- Exercise 5: rank-based fitness shaping ----

def centered_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks mapped linearly to [-0.5, 0.5]; the smallest value gets -0.5."""
    ranks = np.empty(len(values))
    ranks[np.argsort(values)] = np.arange(len(values))
    return ranks / (len(values) - 1) - 0.5


def es_gradient_ranked(f, theta: np.ndarray, sigma: float, n_pairs: int, rng: np.random.Generator) -> np.ndarray:
    """ES gradient estimate in which f-values are replaced by centered ranks."""
    eps = rng.standard_normal((n_pairs, len(theta)))
    vals = np.array([f(theta + sigma * e) for e in eps] + [f(theta - sigma * e) for e in eps])
    shaped = centered_ranks(vals)
    plus, minus = shaped[:n_pairs], shaped[n_pairs:]
    return ((plus - minus)[:, None] * eps).sum(axis=0) / (2 * sigma * n_pairs)

"""Solutions to the exercises of chapter 12.24."""
from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from minhash_lsh import jaccard, lsh_match_probability, lsh_threshold  # noqa: E402


def exercise1_jaccard() -> tuple[float, float]:
    """A = {a, b, c, d}, B = {c, d, e}: intersection {c, d} (2), union {a, b, c, d, e} (5), J = 0.4.

    Under a random hash function the smallest hash value over the union is equally likely to belong to any of its 5
    elements. The two minima are equal exactly when that element is in both sets, which happens for 2 of the 5
    elements. So P(same minimum) = 2/5 = J, which is why the share of agreeing signature positions estimates J."""
    a, b = {"a", "b", "c", "d"}, {"c", "d", "e"}
    return jaccard(a, b), len(a & b) / len(a | b)


def exercise2_s_curve() -> dict[str, float]:
    """P(candidate) = 1 - (1 - s^5)^20. At s = 0.5: s^5 = 0.03125, 1 - 0.96875^20 = 0.470. At s = 0.8: s^5 = 0.328,
    1 - 0.672^20 = 0.9996. The threshold is (1/20)^(1/5) = 0.549."""
    return {"p_0.5": lsh_match_probability(0.5, 20, 5), "p_0.8": lsh_match_probability(0.8, 20, 5), "threshold": lsh_threshold(20, 5)}


def choose_bands(n_hashes: int, target: float) -> tuple[int, int]:
    """The (bands, rows) with bands * rows <= n_hashes whose threshold is closest to `target`; among equals, the one
    that uses the most signature values."""
    best = None
    for r in range(1, n_hashes + 1):
        for b in range(1, n_hashes // r + 1):
            key = (abs(lsh_threshold(b, r) - target), -(b * r))
            if best is None or key < best[0]:
                best = (key, (b, r))
    return best[1]


def expected_variance_after(n: int, g: int) -> float:
    """Expected variance of the fit at generation g (generation 0 is the fit to real data).

    Each fit multiplies the expected variance by (n - 1) / n, because E[sigma_hat^2] = (n - 1) / n sigma^2 for the
    maximum-likelihood estimate, and the next generation's samples have variance equal to the current fit's. By the
    law of total expectation the factors multiply: ((n - 1) / n)^(g + 1). The expected std is smaller than the square
    root of the expected variance (Jensen: the square root is concave), so the std falls even faster."""
    return ((n - 1) / n) ** (g + 1)


def simulated_variance(n: int, g: int, chains: int = 2000, seed: int = 0) -> tuple[float, float]:
    """(mean of squared fitted std after g refits, mean of the fitted std) over `chains` simulations of the Gaussian."""
    rng = np.random.default_rng(seed)
    var = np.empty(chains)
    for c in range(chains):
        data = rng.standard_normal(n)
        for _ in range(g):
            data = rng.normal(data.mean(), data.std(), n)
        var[c] = data.var()
    return float(var.mean()), float(np.sqrt(var).mean())


def majority_accuracy(p1: float, p2: float, p3: float) -> float:
    """Sum over the 8 patterns of right/wrong of the probability of the pattern whenever at least two are right."""
    total = 0.0
    for pattern in itertools.product([True, False], repeat=3):
        if sum(pattern) >= 2:
            prob = 1.0
            for ok, p in zip(pattern, (p1, p2, p3)):
                prob *= p if ok else 1 - p
            total += prob
    return total


def exercise5_notes() -> dict[str, float]:
    """For equal accuracies p the majority has accuracy 3 p^2 - 2 p^3, which exceeds p exactly when p > 0.5 (it is
    below p when p < 0.5). With (0.95, 0.9, 0.7) the majority gets 0.953, just above the best annotator. With one
    excellent and two mediocre annotators, (0.95, 0.6, 0.6), the majority gets 0.816 and loses to the best one: the two
    weaker annotators outvote the strong one too often."""
    return {"equal_0.8": majority_accuracy(0.8, 0.8, 0.8), "mixed": majority_accuracy(0.95, 0.9, 0.7),
            "best_beats_majority": majority_accuracy(0.95, 0.6, 0.6)}


def simulate_majority(p1: float, p2: float, p3: float, n: int = 200_000, seed: int = 0) -> float:
    rng = random.Random(seed)
    hits = 0
    for _ in range(n):
        hits += (rng.random() < p1) + (rng.random() < p2) + (rng.random() < p3) >= 2
    return hits / n

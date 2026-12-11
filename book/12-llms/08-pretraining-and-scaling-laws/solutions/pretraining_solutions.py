"""Solutions to the exercises of chapter 12.8."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pretrain_gpt import normalise  # noqa: E402
from scaling_laws import CHINCHILLA, chinchilla_loss, chinchilla_optimal, fit_power_law, training_flops  # noqa: E402


def exercise1_compute() -> dict[str, float]:
    """Chinchilla (70B parameters, 1.4T tokens) against Gopher (280B parameters, 300B tokens).

    6ND gives 5.88e23 and 5.04e23 FLOPs: the same order of compute, which is the point of the
    comparison. Tokens per parameter: 20 against about 1.07. The paper states that the two used the
    same compute budget; the simple 6ND count puts Chinchilla 17% higher because it ignores attention and
    other details.
    """
    chin, gopher = training_flops(70e9, 1.4e12), training_flops(280e9, 300e9)
    return {"chinchilla": chin, "gopher": gopher, "ratio": chin / gopher,
            "chinchilla_tokens_per_param": 1.4e12 / 70e9, "gopher_tokens_per_param": 300e9 / 280e9}


def exercise2_one_billion(ratio: float = 20.0) -> dict[str, float]:
    """A 1e9-parameter model trained at 20 tokens per parameter sees 2e10 tokens and costs 6 * 1e9 * 2e10 = 1.2e20 FLOPs."""
    n = 1e9
    d = ratio * n
    return {"tokens": d, "flops": training_flops(n, d)}


def _shingles(doc: str, n: int) -> set[tuple[str, ...]]:
    words = normalise(doc).split()
    return {tuple(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def dedup_near(docs: list[str], n: int = 3, threshold: float = 0.8) -> list[str]:
    """Exercise 3: keep a document unless its Jaccard similarity of word n-gram sets with an already kept
    document is at least `threshold`. Quadratic in the number of documents; real pipelines use MinHash
    with locality-sensitive hashing to avoid comparing every pair."""
    kept: list[str] = []
    kept_sets: list[set] = []
    for d in docs:
        s = _shingles(d, n)
        if all(len(s & t) / len(s | t) < threshold for t in kept_sets):
            kept.append(d)
            kept_sets.append(s)
    return kept


def exercise4_extrapolate(sizes, losses, new_size: float) -> float:
    """Fit L = a N^-alpha on the given points and predict the loss at `new_size`.

    Written answer: a floor E is not identifiable from a few noisy points that all lie far above it,
    because E, a and alpha trade off against each other; fix E from outside knowledge or collect more points.

    Worked example: data from L = 1.7 + 400 N^-0.34 at N = 1e5, 1e6, 1e7. The floor-free fit gives
    a = 132.7, alpha = 0.229 and predicts 1.94 at N = 1e8, while the true loss is 2.46: it underestimates
    by 0.52 (21%), because the data bend toward the floor and a pure power law keeps falling.
    """
    a, alpha = fit_power_law(sizes, losses)
    return a * new_size ** (-alpha)


def isoflop_numeric(compute: float, consts: dict[str, float] = CHINCHILLA, points: int = 20001) -> tuple[float, float]:
    """Exercise 5: minimise L(N, C / 6N) over a fine log-spaced grid of N and return (N, D).

    Closed form (Lagrange): with D = C / (6N), dL/dN = -alpha A N^(-alpha-1) + beta B (6/C)^beta N^(beta-1) = 0,
    so N^(alpha+beta) = (alpha A / (beta B)) (C/6)^beta. This function checks that algebra numerically.
    """
    n_opt, _ = chinchilla_optimal(compute, consts["A"], consts["B"], consts["alpha"], consts["beta"])
    grid = np.exp(np.linspace(math.log(n_opt) - 3, math.log(n_opt) + 3, points))
    loss = chinchilla_loss(grid, compute / 6.0 / grid, **consts)
    n = float(grid[int(np.argmin(loss))])
    return n, compute / 6.0 / n


def budget_for_ratio(r: float, consts: dict[str, float] = CHINCHILLA) -> float:
    """Exercise 5: the compute C at which the optimal D_opt / N_opt equals r.

    N_opt = G (C/6)^(beta/(alpha+beta)) and D_opt = (C/6) / N_opt, so
    D_opt / N_opt = (C/6) / N_opt^2 = (C/6)^(1 - 2 beta/(alpha+beta)) / G^2 = (C/6)^((alpha-beta)/(alpha+beta)) / G^2.
    Solving for C gives C = 6 (r G^2)^((alpha+beta)/(alpha-beta)). The ratio grows with C exactly when
    alpha > beta (the exponent is positive): the parameter term decays faster than the data term, so
    extra compute is better spent on tokens. With alpha = beta the ratio is constant. For the
    chapter's constants, r = 20 is reached at C = 7.6e16 FLOPs (N = 25 million, D = 0.50 billion).
    """
    a, b = consts["alpha"], consts["beta"]
    if a == b:
        raise ValueError("with alpha == beta the ratio does not depend on C")
    G = (a * consts["A"] / (b * consts["B"])) ** (1.0 / (a + b))
    return 6.0 * (r * G * G) ** ((a + b) / (a - b))


def exercise2_days(flops_per_second: float = 1e14, ratio: float = 20.0) -> float:
    """Exercise 2, continued: 1.2e20 FLOPs at 1e14 FLOP/s is 1.2e6 seconds, about 13.9 days."""
    return exercise2_one_billion(ratio)["flops"] / flops_per_second / 86400.0

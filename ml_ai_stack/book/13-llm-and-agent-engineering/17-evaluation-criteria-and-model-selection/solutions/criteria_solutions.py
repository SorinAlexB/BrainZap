"""Solutions to the exercises of chapter 13.17."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from generation_quality import auroc  # noqa: E402
from model_selection import ModelCard, pareto_front  # noqa: E402


def exercise1_auroc() -> tuple[float, float]:
    """Positives (false claims): 0.9 and 0.4. Negatives (true claims): 0.8 and 0.3. Pairs: 0.9>0.8 yes, 0.9>0.3 yes,
    0.4>0.8 no, 0.4>0.3 yes: 3 of 4, AUROC = 0.75. A checker with one score for everything has every pair tied, each
    counting one half: AUROC = 0.5."""
    return auroc([0.9, 0.8, 0.4, 0.3], [1, 0, 1, 0]), auroc([0.5] * 4, [1, 0, 1, 0])


def exercise2_front() -> list[str]:
    """B is dominated by A (same quality, lower cost and latency). C is not dominated (best quality), D is not (cheapest
    and fastest), A is not. Front = A, C, D. B would be dropped whatever the weights."""
    cards = [ModelCard(n, q, c, l, True, False, 8000, False) for n, q, c, l in
             [("A", 0.80, 5, 2.0), ("B", 0.80, 8, 2.5), ("C", 0.90, 9, 3.0), ("D", 0.70, 2, 1.0)]]
    return sorted(m.name for m in pareto_front(cards))


def effective_benchmarks(corr: np.ndarray) -> float:
    """Participation ratio of the eigenvalues: eight identical benchmarks have one eigenvalue 8 and the rest 0, giving
    64 / 64 = 1; eight uncorrelated ones have eight eigenvalues of 1, giving 64 / 8 = 8."""
    lam = np.clip(np.linalg.eigvalsh(corr), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def best_by_weights(models: list[ModelCard], wq: float, wc: float, wl: float) -> ModelCard:
    q = np.array([m.quality for m in models]); c = np.array([m.cost for m in models]); l = np.array([m.latency for m in models])
    norm = lambda v: (v - v.min()) / (v.max() - v.min() or 1.0)       # noqa: E731
    score = wq * norm(q) - wc * norm(c) - wl * norm(l)
    return models[int(np.argmax(score))]


def exercise4_winner_on_front(models: list[ModelCard], trials: int = 200, seed: int = 0) -> bool:
    """A model that is dominated can never win: the dominating model has a weakly higher normalised quality and weakly
    lower normalised cost and latency, hence a weighted score at least as high (strictly higher if one attribute is
    strictly better and its weight is positive). Ties are broken by position, so we compare names against the front
    with strict domination excluded."""
    rng = random.Random(seed)
    front = {m.name for m in pareto_front(models)}
    for _ in range(trials):
        w = [rng.random() + 1e-6 for _ in range(3)]
        if best_by_weights(models, *w).name not in front:
            return False
    return True


def items_needed(d: float, q: float, z_alpha: float = 1.96, z_power: float = 0.84) -> int:
    """The test statistic d / sqrt(q / n) must exceed z_alpha + z_power for 80 percent power at a two-sided 5 percent
    level, so n = (z_alpha + z_power)^2 q / d^2."""
    return math.ceil((z_alpha + z_power) ** 2 * q / d ** 2)


def detection_rate(n: int, d: float, q: float, trials: int = 600, seed: int = 0) -> float:
    """Share of simulated paired comparisons in which the drop is flagged: each item flips from right to wrong with
    probability (q + d) / 2 and from wrong to right with probability (q - d) / 2 of the items, giving discordance q."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(trials):
        u = rng.random(n)
        diff = np.where(u < (q + d) / 2, -1, np.where(u < q, 1, 0))     # -1: got worse, +1: got better, 0: no change
        se = diff.std(ddof=1) / math.sqrt(n)
        hits += diff.mean() + 1.96 * se < 0
    return hits / trials

"""Reference solutions for the chapter 13.13 exercises.

Exercise 5 (written). A golden set for a refund-support agent, sketch:
- Sources: a sample of real (anonymized) conversations, every past incident,
  and hand-written edge cases; about 200 to start, growing with each bug fix.
- Tags/slices: intent (refund, delivery, account, out of scope), difficulty,
  language, has-typos, adversarial (injection attempts), policy edge cases
  (refund just after the 30-day window).
- References: the correct final action (refund / deny / escalate) and the
  facts the reply must contain; graded by code for the action and a rubric
  or calibrated judge for the reply.
- Agent metrics: task success, wrong tool, bad arguments, steps, cost, time,
  and pass^k over k = 3 to 5 runs per task.
- Hygiene: a held-out split never used for tuning; per-slice CIs; a CI gate
  with a paired bootstrap and a list of regressed examples on every change.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np


def required_n(p: float, half_width: float, z: float = 1.96) -> int:
    """Exercise 1: examples needed so a 0/1 score near p has a normal-approx
    CI of +/- half_width: n = z^2 p (1 - p) / h^2, rounded up."""
    return math.ceil(z * z * p * (1 - p) / half_width ** 2)


def mcnemar_exact(new: np.ndarray, old: np.ndarray) -> tuple[int, int, float]:
    """Exercise 2: exact McNemar test for paired 0/1 outcomes.

    Only discordant pairs carry information: b = old right & new wrong,
    c = old wrong & new right. Under H0 (no difference) each discordant pair
    is equally likely to go either way, so min(b, c) ~ Binomial(b + c, 1/2).
    Returns (b, c, two-sided p-value)."""
    new, old = np.asarray(new).astype(int), np.asarray(old).astype(int)
    b = int(((old == 1) & (new == 0)).sum())
    c = int(((old == 0) & (new == 1)).sum())
    n, k = b + c, min(b, c)
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(1.0, 2 * tail)


def debiased_pairwise(judge: Callable[..., str], question: str, a: str, b: str, ref: str) -> str:
    """Exercise 3: judge both orders; return 'a', 'b' or 'tie' if they disagree."""
    first = judge(question, a, b, ref)
    second = judge(question, b, a, ref)
    a_wins_1, a_wins_2 = first == "first", second == "second"
    if a_wins_1 and a_wins_2:
        return "a"
    if not a_wins_1 and not a_wins_2:
        return "b"
    return "tie"


def cluster_bootstrap_ci(scores: np.ndarray, clusters: np.ndarray, n_boot: int = 10_000,
                         level: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Exercise 4: resample whole clusters (e.g. all questions about one
    document), not single examples, because examples in a cluster are
    correlated. Returns (mean, low, high) of the example-level mean."""
    rng = np.random.default_rng(seed)
    scores, clusters = np.asarray(scores, float), np.asarray(clusters)
    ids = np.unique(clusters)
    sums = np.array([scores[clusters == c].sum() for c in ids])
    counts = np.array([(clusters == c).sum() for c in ids])
    pick = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    alpha = (1 - level) / 2
    return float(scores.mean()), float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def pass_hat_k_brute(outcomes: list[bool], k: int) -> float:
    """Exercise 6: average of 'all k succeed' over every k-subset of the n run outcomes."""
    from itertools import combinations
    subsets = list(combinations(range(len(outcomes)), k))
    return sum(all(outcomes[i] for i in s) for s in subsets) / len(subsets)


def pass_hat_k_product(n: int, c: int, k: int) -> float:
    """Exercise 6: C(c, k) / C(n, k) as prod_{i<k} (c - i) / (n - i); no huge binomials.

    For 10 runs with 7 successes and k = 3 the unbiased value is 35/120 = 0.292,
    while the plug-in (7/10)^3 = 0.343 is larger: sampling without replacement
    from a finite set of runs makes 'all k succeed' less likely than independent
    draws would. Averaged over tasks of unequal difficulty, the pooled plug-in
    differs from the mean of the per-task values because E[p_i^k] != (E p_i)^k.
    """
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("need 0 <= c <= n and 1 <= k <= n")
    out = 1.0
    for i in range(k):
        out *= (c - i) / (n - i)
    return max(out, 0.0)


# Exercise 5, retrieval and release part (written).
# Label relevance by sampling a few hundred real questions, retrieving the top 20 with the current
# and a baseline retriever, and having two reviewers mark each article relevant or not (measure their
# kappa). Report recall@k for the k the prompt actually uses (did the answer reach the model?), MRR
# and nDCG@k for ordering, faithfulness of answers to the passages (claim-level judge, versioned),
# and end-to-end accuracy, with failures sorted into retrieval miss, unfaithful generation and ignored
# context, sliced by article type and language. The prompt release gate: the new version is evaluated
# on the golden set with a paired bootstrap (no drop beyond the tolerance, regressed examples listed),
# must pass every adversarial case (injection inside tickets and articles, refund requests the user
# may not make, system-prompt extraction), must render with exactly the declared variables, and is
# released by moving a label, with rollback and an audit entry.

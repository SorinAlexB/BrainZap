"""Solutions to the exercises of chapter 12.16."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from majority_vote import answer_probs, exact_vote_accuracy  # noqa: E402
from verifiable_rl import advantages, policy_gradient, sample_group, outcome_rewards  # noqa: E402


def votes_needed(p: float, k: int, target: float, max_n: int = 25) -> int | None:
    """Exercise 3: the smallest odd n whose majority vote reaches `target` accuracy, or None up to max_n.

    Odd n only, so that ties never muddy the comparison. Returns None if the target is
    not reached (for example, p below the best wrong answer's probability makes voting
    worse, not better).
    """
    probs = answer_probs(p, k)
    for n in range(1, max_n + 1, 2):
        if exact_vote_accuracy(probs, n) >= target:
            return n
    return None


def weighted_vote(answers: list[str], scores: list[float]) -> str:
    """Exercise 4: the answer whose samples have the largest total verifier score.

    Ties go to the answer that appeared first. With all scores equal this is
    plain majority voting.
    """
    if len(answers) != len(scores) or not answers:
        raise ValueError("need equal-length, non-empty lists")
    totals: dict[str, float] = defaultdict(float)
    for a, s in zip(answers, scores):
        totals[a] += s
    return max(totals, key=totals.get)  # max returns the first maximal key in insertion order


def mean_baseline_ratio(theta: np.ndarray, group: int, trials: int, seed: int) -> np.ndarray:
    """Exercise 5: average gradient with the group-mean baseline divided by the average with leave-one-out.

    Since (r - mean of all G) = (G - 1)/G * (r - mean of the other G - 1), every ratio is (G - 1)/G.
    """
    rng = np.random.default_rng(seed)
    mean_est = np.zeros(len(theta))
    loo_est = np.zeros(len(theta))
    for _ in range(trials):
        a = sample_group(theta, group, rng)
        r = outcome_rewards(a)
        mean_est += policy_gradient(theta, a, advantages(r, baseline="mean"))
        loo_est += policy_gradient(theta, a, advantages(r, baseline="leave_one_out"))
    return mean_est / loo_est

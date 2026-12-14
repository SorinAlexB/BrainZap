"""Reference solutions for the chapter 13.1 exercises.

Exercise 2 (written). Prompt A scores 20/25 = 0.80, prompt B 21/25 = 0.84, each
on its own 25 items. The Wilson intervals are about [0.61, 0.91] and
[0.65, 0.94]: they overlap almost completely, so the data cannot tell the
prompts apart. Even on the same 25 items, a 1-item difference gives McNemar
p = 1.0 if it is the only discordant item. To see a 4-point gain you need
hundreds of items, scored on the same items so a paired test can be used.
"""
from __future__ import annotations

import math
import random
from itertools import permutations

from prompting import LABELS, Z95, evaluate


def confusion_matrix(items, predictions, labels=LABELS) -> dict[str, dict[str, int]]:
    """counts[gold][pred]; an unparseable prediction is counted under the key 'none'."""
    counts = {g: {p: 0 for p in (*labels, "none")} for g in labels}
    for (_, gold), pred in zip(items, predictions):
        counts[gold][pred if pred in labels else "none"] += 1
    return counts


def paired_bootstrap_diff(a_correct, b_correct, n_boot: int = 2000, seed: int = 0,
                          level: float = 0.95) -> tuple[float, float, float]:
    """(observed acc_B - acc_A, lower, upper) from a paired percentile bootstrap.

    Items are resampled with replacement and both prompts keep their score on
    each resampled item, so the pairing is preserved.
    """
    n = len(a_correct)
    if n == 0 or n != len(b_correct):
        raise ValueError("need two equal, non-empty score lists")
    rng = random.Random(seed)
    d = [int(b) - int(a) for a, b in zip(a_correct, b_correct)]
    stats = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = stats[int((1 - level) / 2 * n_boot)]
    hi = stats[min(n_boot - 1, int((1 + level) / 2 * n_boot))]
    return sum(d) / n, lo, hi


def order_sensitivity(make_messages, model, examples, items) -> dict:
    """Score a few-shot prompt under every ordering of its examples.

    `make_messages(text, examples)` builds the message list. Returns the min,
    max and mean accuracy and the best ordering.
    """
    scores = []
    for order in permutations(examples):
        acc = evaluate(lambda t, o=list(order): make_messages(t, o), model, items).accuracy
        scores.append((acc, list(order)))
    accs = [a for a, _ in scores]
    best = max(scores, key=lambda s: s[0])
    return {"min": min(accs), "max": max(accs), "mean": sum(accs) / len(accs),
            "n_orders": len(accs), "best_order": best[1]}


def min_items(p: float, half_width: float, z: float = Z95) -> int:
    """Smallest n whose normal-approximation interval p +- z*sqrt(p(1-p)/n) has the given half-width."""
    if not 0 < half_width < 1:
        raise ValueError("half_width must be in (0, 1)")
    return math.ceil(z**2 * p * (1 - p) / half_width**2)


def select_on_dev(candidates: dict, model, dev, test) -> dict:
    """Pick the best prompt on dev, then report its dev and test accuracy.

    `candidates` maps a name to a make_messages function. Because the winner is
    chosen as the maximum of noisy dev scores, its dev score is biased upward
    (the winner's curse); the test score is the honest estimate.
    """
    dev_scores = {name: evaluate(f, model, dev).accuracy for name, f in candidates.items()}
    winner = max(dev_scores, key=dev_scores.get)
    return {"winner": winner, "dev": dev_scores[winner],
            "test": evaluate(candidates[winner], model, test).accuracy, "all_dev": dev_scores}

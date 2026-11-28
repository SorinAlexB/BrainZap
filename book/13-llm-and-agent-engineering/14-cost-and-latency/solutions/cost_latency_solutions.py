"""Solutions to the exercises of chapter 13.14."""
from __future__ import annotations

import math

from llm_cost import LARGE, SMALL, Usage, bow_vector, cosine, cost, evaluate_strategy, make_queries


def cached_call_cost() -> tuple[float, float, float]:
    """Exercise 1. (cached cost, uncached cost, factor).

    Cached: 4,000 * 4 * 0.1 + 500 * 4 + 200 * 20 = 1,600 + 2,000 + 4,000 = 7,600 per million = $0.0076.
    Uncached: 4,500 * 4 + 4,000 = 22,000 per million = $0.0220. Factor 2.9. Output dominates what is left.
    """
    with_cache = cost(Usage(500, 200, cache_read_tokens=4000), LARGE)
    without = cost(Usage(4500, 200), LARGE)
    return with_cache, without, without / with_cache


def slots(rate: float, latency_s: float) -> float:
    """Exercise 2. Little's law, L = rate * latency: 30 * 4 = 120 in flight on average; 30 * 12 = 360 at p99.

    Use the p99 (or p95) figure when you must avoid queueing or rejection during slow periods, and the mean for
    average utilisation. A rate limit should be set against the peak, so the tail figure is the safer one.
    """
    return rate * latency_s


def break_even_requests(w: float, r: float) -> int:
    """Exercise 3. Smallest n with w + r (n - 1) < n, i.e. n > (w - r) / (1 - r).

    For w = 1.25 and r = 0.1: n > 1.15 / 0.9 = 1.28, so n = 2 (1.35 against 2 prefix-costs). For w = 1 there
    is no write premium: at n = 1 the two are equal, and from n = 2 caching is strictly cheaper (1.1 against 2),
    so the answer is again 2. With one request only, caching with a premium loses.
    """
    if r >= 1:
        raise ValueError("reads must be cheaper than normal input")
    n = 1
    while not (w + r * (n - 1) < n):
        n += 1
    return n


def cascade_expected(frac_hard: float) -> tuple[float, float]:
    """Exercise 4. Exact expected accuracy and cost per query (large call = 1 unit; small = 1/16)."""
    p_small = {False: 0.95, True: 0.55}
    p_large = {False: 0.97, True: 0.90}

    def acc(h: bool) -> float:
        s, l = p_small[h], p_large[h]
        return s * (0.95 + 0.05 * l) + (1 - s) * 0.8 * l

    def esc(h: bool) -> float:
        s = p_small[h]
        return (1 - s) * 0.8 + s * 0.05

    accuracy = (1 - frac_hard) * acc(False) + frac_hard * acc(True)
    e = (1 - frac_hard) * esc(False) + frac_hard * esc(True)
    return accuracy, 1 / 16 + e


def simulated_cascade(n: int = 20000, frac_hard: float = 0.3) -> tuple[float, float]:
    """The chapter's simulation, for comparison with `cascade_expected` (cost in units of the large call)."""
    r = evaluate_strategy(make_queries(n, frac_hard, seed=1), "cascade")
    large_call = evaluate_strategy(make_queries(10, frac_hard, seed=1), "large")["cost_per_1k"]
    return r["accuracy"], r["cost_per_1k"] / large_call


PAIRS = [
    ("how do I reset my password", "how can I change my password", True),
    ("what are your opening hours", "when are you open", True),
    ("where is the office located", "what is the office address", True),
    ("do you ship abroad", "can you ship to other countries", True),
    ("how do I cancel my subscription", "I want to cancel my subscription", True),
    ("how much does the monthly plan cost", "what is the price of the monthly plan", True),
    ("can I get a refund", "how do I get a refund", True),
    ("how do I delete my account", "I want to delete my account", True),
    ("how do I reset my password", "how do I reset my router", False),
    ("what are your opening hours", "what are your delivery fees", False),
    ("where is the office located", "where is my order", False),
    ("do you ship abroad", "do you sell gift cards", False),
    ("how do I cancel my subscription", "how do I cancel my order", False),
    ("how much does the monthly plan cost", "how much does shipping cost", False),
    ("can I get a refund", "can I get an invoice", False),
    ("how do I delete my account", "how do I delete a message", False),
]


def threshold_sweep(pairs, thresholds) -> list[dict]:
    """Exercise 5. Precision and recall of 'hit when cosine >= threshold' on labelled same/different pairs."""
    sims = [cosine(bow_vector(a), bow_vector(b)) for a, b, _ in pairs]
    labels = [same for _, _, same in pairs]
    out = []
    for t in thresholds:
        pred = [s >= t for s in sims]
        tp = sum(p and y for p, y in zip(pred, labels))
        fp = sum(p and not y for p, y in zip(pred, labels))
        fn = sum((not p) and y for p, y in zip(pred, labels))
        out.append({"threshold": t, "precision": tp / (tp + fp) if tp + fp else 1.0, "recall": tp / (tp + fn)})
    return out

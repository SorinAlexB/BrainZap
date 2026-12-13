"""Solutions to the exercises of chapter 15.16. Written answers are in the docstrings."""
from __future__ import annotations

import math

from agent_patterns import makespan_ms, majority_accuracy


def votes_needed(p: float, target: float, n_max: int = 999) -> int | None:
    """Exercise 1: the smallest odd n whose majority vote reaches `target` accuracy, or None.

    For p = 0.7 and a target of 0.95, n = 17 (n = 15 gives 0.94999, just short). Each extra vote costs a model call, and the gain
    per vote shrinks. If p <= 0.5 voting cannot help: the majority is then wrong at least as often.
    The answer assumes independent errors; correlated samples need more votes, or never get there.
    """
    for n in range(1, n_max + 1, 2):
        if majority_accuracy(n, p) >= target:
            return n
    return None


def chain_with_gates(p: float, n: int, catch: float) -> dict[str, float]:
    """Exercise 2: a chain of n steps, each correct with probability p. After each step a gate
    stops the chain when it sees an error, catching each error with probability `catch`.

    Per step the chain continues with probability 1 - (1 - p) * catch, so
    P(finishes) = (1 - (1 - p) * catch) ** n, P(correct) = p ** n, and
    P(finishes with a wrong output) = P(finishes) - P(correct).
    For p = 0.9, n = 5, catch = 0.8: correct 0.590, wrong 0.069, stopped 0.341.
    Without gates (catch = 0) all 0.410 of the failures are silent wrong outputs; with gates 0.341
    become visible stops that can be retried or sent to a human, and 0.069 stay silent.
    """
    finishes = (1 - (1 - p) * catch) ** n
    correct = p**n
    return {"correct": correct, "wrong": finishes - correct, "stopped": 1 - finishes}


def workers_for_deadline(latencies: list[float], deadline_ms: float) -> int | None:
    """Exercise 3: the fewest workers whose makespan is within the deadline, or None if even one
    worker per job cannot make it (the longest single job is above the deadline)."""
    for w in range(1, len(latencies) + 1):
        if makespan_ms(latencies, w) <= deadline_ms:
            return w
    return None


def evaluator_rounds(q: float, max_rounds: int) -> dict[str, float]:
    """Exercise 4: each round independently passes the evaluator with probability q.

    P(pass within R rounds) = 1 - (1 - q)^R and the expected number of generate calls is
    sum_{k=0}^{R-1} (1 - q)^k = (1 - (1 - q)^R) / q. For q = 0.5 and R = 4: 0.9375 and 1.875.
    With a model judge, double the calls (one generate and one evaluate per round).
    """
    fail_all = (1 - q) ** max_rounds
    return {"p_pass": 1 - fail_all, "expected_generate_calls": (1 - fail_all) / q}


def has_repeated_action(trace: list[str], limit: int = 2) -> bool:
    """Exercise 5: True when the same `Action:` line appears at least `limit` times in a ReAct trace.

    A repeated identical action with the same arguments cannot give new information from a
    deterministic tool, so it signals a loop. A step limit stops it too, but later and at a higher cost.
    """
    seen: dict[str, int] = {}
    for entry in trace:
        for line in entry.split("\n"):
            if line.startswith("Action:"):
                seen[line] = seen.get(line, 0) + 1
                if seen[line] >= limit:
                    return True
    return False


def threshold_for_load(amounts: list[float], max_share: float) -> float:
    """Exercise 6: the smallest approval threshold t (an action needs approval when amount > t)
    such that at most `max_share` of the actions need approval.

    Sort the amounts; the answer is the amount at the cut that leaves floor(max_share * N) actions above.
    It trades human load against risk: everything below t runs unreviewed, so t is also the largest
    loss one unreviewed action can cause, which is the number to set with the business.
    """
    ordered = sorted(amounts)
    allowed = math.floor(max_share * len(ordered))
    if allowed >= len(ordered):
        return ordered[0] - 1 if ordered else 0.0
    return ordered[len(ordered) - allowed - 1]

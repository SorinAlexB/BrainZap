"""Designing an evaluation pipeline: turn versus task scoring, business metrics, a mix of methods, and testing the
evaluator itself (chapter 13.17, Step 5)."""
from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_P = Path(__file__).resolve().parents[2] / "01-prompting" / "src"
if str(_P) not in sys.path:
    sys.path.append(str(_P))
from prompting import wilson_interval  # noqa: E402


# ------------------------------------------------------------------ turn-based versus task-based

def simulate_dialogues(n: int = 2000, turns: int = 5, p_turn_ok: float = 0.88, recover: float = 0.6, seed: int = 0
                       ) -> tuple[float, float]:
    """Each dialogue has `turns` assistant turns. A turn is correct with probability p_turn_ok; after a wrong turn the
    user corrects it and the next turn repairs the mistake with probability `recover`. A wrong *last* turn cannot be
    repaired. Returns (share of correct turns, share of dialogues whose task succeeded = no unrepaired error)."""
    rng = random.Random(seed)
    ok_turns = succeeded = 0
    for _ in range(n):
        pending = False                     # an error that a later turn may still repair
        failed = False
        for t in range(turns):
            if pending and rng.random() < recover:
                pending = False
            if rng.random() < p_turn_ok:
                ok_turns += 1
            else:
                pending = True
        failed = pending
        succeeded += not failed
    return ok_turns / (n * turns), succeeded / n


# ------------------------------------------------------------------ correct but not good

CRITERIA = {
    "correct": lambda ans, gold: gold.lower() in ans.lower(),
    "concise": lambda ans, gold: len(ans.split()) <= 12,
    "polite": lambda ans, gold: not any(w in ans.lower() for w in ("obviously", "as i said", "just read")),
    "no hedging": lambda ans, gold: not any(w in ans.lower() for w in ("maybe", "i think", "probably")),
}


def criteria_report(answers: list[str], gold: list[str]) -> dict[str, float]:
    """Share of answers meeting each criterion, and the share meeting all of them."""
    out = {name: float(np.mean([f(a, g) for a, g in zip(answers, gold)])) for name, f in CRITERIA.items()}
    out["all criteria"] = float(np.mean([all(f(a, g) for f in CRITERIA.values()) for a, g in zip(answers, gold)]))
    return out


# ------------------------------------------------------------------ from a quality rate to a business number

def automatable_tickets(k: int, n: int, tickets_per_month: int) -> tuple[float, float, float]:
    """If an answer can be sent without review exactly when it is consistent with the facts, the share of tickets that
    can be automated equals the consistency rate. Returns (tickets, low, high) per month from k consistent of n checked."""
    lo, hi = wilson_interval(k, n)
    return k / n * tickets_per_month, lo * tickets_per_month, hi * tickets_per_month


# ------------------------------------------------------------------ a mix of methods

@dataclass
class Method:
    name: str
    share_of_traffic: float
    cost_per_item: float
    sensitivity: float          # share of true failures it flags
    false_alarm: float          # share of good items it flags


def method_mix_report(methods: list[Method], requests: int = 100_000, failure_rate: float = 0.08) -> list[dict]:
    """For each method: items checked, cost, and the failure-rate estimate with its 95 percent half-width. The estimate
    of a method with imperfect sensitivity is biased; the half-width shows only the sampling noise."""
    rows = []
    for m in methods:
        n = int(requests * m.share_of_traffic)
        flag_rate = failure_rate * m.sensitivity + (1 - failure_rate) * m.false_alarm
        k = round(flag_rate * n)
        lo, hi = wilson_interval(k, n)
        rows.append({"method": m.name, "items": n, "cost": n * m.cost_per_item, "estimate": k / n, "half_width": (hi - lo) / 2,
                     "bias": flag_rate - failure_rate})
    return rows


# ------------------------------------------------------------------ evaluating the evaluator

class StochasticJudge:
    """A judge that scores an item in [0, 1]: the item's true quality plus noise whose size grows with temperature."""

    def __init__(self, temperature: float = 0.7, seed: int = 0) -> None:
        self.temperature = temperature
        self.rng = random.Random(seed)

    def score(self, true_quality: float) -> float:
        return min(1.0, max(0.0, true_quality + self.rng.gauss(0, 0.25 * self.temperature)))


def rerun_spread(true_quality: list[float], temperature: float, reruns: int = 10) -> tuple[float, float]:
    """Run the same pipeline `reruns` times and report the mean of the score and its standard deviation across runs."""
    means = []
    for r in range(reruns):
        judge = StochasticJudge(temperature, seed=r)
        means.append(float(np.mean([judge.score(q) for q in true_quality])))
    return float(np.mean(means)), float(np.std(means, ddof=1))


def metric_correlation(a: list[float], b: list[float]) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def eval_cost_share(eval_cost: float, serving_cost: float) -> float:
    """What share of the total spend goes to evaluating."""
    return eval_cost / (eval_cost + serving_cost)

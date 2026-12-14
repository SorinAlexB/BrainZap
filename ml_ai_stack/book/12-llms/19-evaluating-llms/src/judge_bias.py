"""A simulated pairwise LLM judge with position and length bias, plus Cohen's kappa (chapter 12.19).

The judge sees answers X (shown first) and Y (shown second) and says which is better:

    P(first wins) = sigmoid( skill * (q_first - q_second)
                             + position_bias
                             + length_bias * ln(len_first / len_second) )

q is the true quality of an answer. skill > 0 means the judge notices quality;
position_bias > 0 favours whatever is shown first; length_bias > 0 favours the
longer answer. The three numbers are set by us, not measured from a real model:
the point is to show how such biases are measured and what removes them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass(frozen=True)
class JudgeParams:
    skill: float = 2.0
    position_bias: float = 0.0
    length_bias: float = 0.0


@dataclass(frozen=True)
class Answer:
    quality: float
    length: float


def p_first_wins(first: Answer, second: Answer, j: JudgeParams) -> float:
    """Probability that the judge picks the answer shown first."""
    z = (j.skill * (first.quality - second.quality) + j.position_bias
         + j.length_bias * math.log(first.length / second.length))
    return sigmoid(z)


def p_a_wins_single_order(a: Answer, b: Answer, j: JudgeParams) -> float:
    """P(judge picks A) when A is always shown first."""
    return p_first_wins(a, b, j)


def score_a_both_orders(a: Answer, b: Answer, j: JudgeParams) -> float:
    """Expected score of A when each pair is judged twice, in both orders (independent calls).

    A earns 1 if it wins both times, 0 if it loses both, 0.5 if the two verdicts disagree.
    """
    p_ab = p_first_wins(a, b, j)               # A first
    p_ba = 1.0 - p_first_wins(b, a, j)         # B first, so A wins when B does not
    return p_ab * p_ba + 0.5 * (p_ab * (1 - p_ba) + (1 - p_ab) * p_ba)


def inconsistency_rate(a: Answer, b: Answer, j: JudgeParams) -> float:
    """P(the two orders give different winners)."""
    p_ab = p_first_wins(a, b, j)
    p_ba = 1.0 - p_first_wins(b, a, j)
    return p_ab * (1 - p_ba) + (1 - p_ab) * p_ba


def simulate_single_order(a: Answer, b: Answer, j: JudgeParams, trials: int, rng: np.random.Generator) -> float:
    """Monte Carlo estimate of p_a_wins_single_order."""
    return float(np.mean(rng.random(trials) < p_first_wins(a, b, j)))


def judge_accuracy(pairs: Sequence[tuple[Answer, Answer]], j: JudgeParams, both_orders: bool) -> float:
    """Expected fraction of pairs on which the better answer (higher quality, A in each pair) is preferred.

    Pairs are given with the truly better answer first. In single-order mode the better
    answer is always shown first; in both-orders mode we use the expected score.
    """
    total = 0.0
    for a, b in pairs:
        total += score_a_both_orders(a, b, j) if both_orders else p_a_wins_single_order(a, b, j)
    return total / len(pairs)


def cohen_kappa(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Cohen's kappa: agreement beyond chance. 1 is perfect, 0 is what chance alone gives.

    kappa = (p_o - p_e) / (1 - p_e), p_o the observed agreement, p_e the agreement expected
    if both raters labelled independently with their own label frequencies.
    """
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("need two non-empty label lists of the same length")
    n = len(labels_a)
    classes = sorted(set(labels_a) | set(labels_b))
    p_o = sum(x == y for x, y in zip(labels_a, labels_b)) / n
    p_e = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in classes)
    if p_e == 1.0:
        return 1.0
    return (p_o - p_e) / (1 - p_e)

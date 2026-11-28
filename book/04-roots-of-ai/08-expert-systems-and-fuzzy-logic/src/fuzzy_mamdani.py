"""Fuzzy sets and Mamdani / Sugeno inference on a sampled universe.

A membership function maps a crisp value to a degree in [0, 1]. Fuzzy sets over
an output universe are stored as arrays sampled on a fixed grid.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def triangular(a: float, b: float, c: float) -> Callable:
    """Membership rising from 0 at a to 1 at b, falling to 0 at c. a == b or b == c gives a shoulder."""
    def mu(x):
        x = np.asarray(x, dtype=float)
        left = np.where(b > a, (x - a) / max(b - a, 1e-12), (x >= b).astype(float))
        right = np.where(c > b, (c - x) / max(c - b, 1e-12), (x <= b).astype(float))
        return np.clip(np.minimum(left, right), 0.0, 1.0)
    return mu


def trapezoidal(a: float, b: float, c: float, d: float) -> Callable:
    """0 below a, rising to 1 at b, flat to c, falling to 0 at d (a == b or c == d gives a shoulder)."""
    def mu(x):
        x = np.asarray(x, dtype=float)
        left = np.where(b > a, (x - a) / max(b - a, 1e-12), (x >= b).astype(float))
        right = np.where(d > c, (d - x) / max(d - c, 1e-12), (x <= c).astype(float))
        return np.clip(np.minimum(np.minimum(left, 1.0), right), 0.0, 1.0)
    return mu


def gaussian(mean: float, sigma: float) -> Callable:
    return lambda x: np.exp(-0.5 * ((np.asarray(x, dtype=float) - mean) / sigma) ** 2)


# Zadeh's operators for union, intersection and complement
def f_and(a, b):
    return np.minimum(a, b)


def f_or(a, b):
    return np.maximum(a, b)


def f_not(a):
    return 1.0 - np.asarray(a, dtype=float)


def centroid(x: np.ndarray, mu: np.ndarray) -> float:
    """Centre of gravity of a sampled membership function: ∫ x mu dx / ∫ mu dx (trapezoid rule)."""
    area = np.trapezoid(mu, x)
    if area == 0:
        raise ValueError("empty fuzzy set: no rule fired")
    return float(np.trapezoid(x * mu, x) / area)


@dataclass(frozen=True)
class FuzzyRule:
    """IF each (variable is term) in `antecedent` THEN output is `consequent` (AND = min)."""
    antecedent: tuple[tuple[str, str], ...]
    consequent: str


class MamdaniSystem:
    def __init__(self, inputs: dict[str, dict[str, Callable]], output_range: tuple[float, float],
                 output_terms: dict[str, Callable], rules: list[FuzzyRule], grid: int = 1001):
        self.inputs, self.output_terms, self.rules = inputs, output_terms, rules
        self.x = np.linspace(output_range[0], output_range[1], grid)

    def fuzzify(self, values: dict[str, float]) -> dict[str, dict[str, float]]:
        return {var: {term: float(mu(values[var])) for term, mu in terms.items()}
                for var, terms in self.inputs.items()}

    def firing_strengths(self, values: dict[str, float]) -> list[float]:
        degrees = self.fuzzify(values)
        return [min(degrees[var][term] for var, term in r.antecedent) for r in self.rules]

    def aggregate(self, values: dict[str, float]) -> np.ndarray:
        """Clip each consequent at its rule's firing strength, then take the pointwise max."""
        out = np.zeros_like(self.x)
        for strength, r in zip(self.firing_strengths(values), self.rules):
            out = np.maximum(out, np.minimum(strength, self.output_terms[r.consequent](self.x)))
        return out

    def infer(self, values: dict[str, float]) -> float:
        return centroid(self.x, self.aggregate(values))


def sugeno_infer(strengths: list[float], constants: list[float]) -> float:
    """Zero-order Sugeno: weighted average of constant outputs, weights = firing strengths."""
    w = np.asarray(strengths, dtype=float)
    if w.sum() == 0:
        raise ValueError("no rule fired")
    return float((w * np.asarray(constants)).sum() / w.sum())

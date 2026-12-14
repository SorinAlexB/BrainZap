"""Riemann sums, the trapezoid rule and Monte Carlo integration (chapter 2.14)."""
from __future__ import annotations

from typing import Callable

import numpy as np

Func = Callable[[np.ndarray], np.ndarray]


def riemann_sum(f: Func, a: float, b: float, n: int, rule: str = "midpoint") -> float:
    """Sum of n equal-width rectangles on [a, b]; height from the left end,
    right end or midpoint of each piece. f must accept NumPy arrays."""
    if n < 1:
        raise ValueError("n must be at least 1")
    h = (b - a) / n
    offset = {"left": 0.0, "right": 1.0, "midpoint": 0.5}[rule]
    x = a + (np.arange(n) + offset) * h
    return float(h * np.sum(f(x)))


def trapezoid(f: Func, a: float, b: float, n: int) -> float:
    """Trapezoid rule with n equal pieces: h * (f0/2 + f1 + ... + f_{n-1} + fn/2)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return float(h * (y[0] / 2 + y[1:-1].sum() + y[-1] / 2))


def cumulative_trapezoid(y, x) -> np.ndarray:
    """Running integral of sampled values y(x), starting at 0 (same length as x)."""
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    pieces = np.diff(x) * (y[1:] + y[:-1]) / 2
    return np.concatenate([[0.0], np.cumsum(pieces)])


def monte_carlo(f: Func, lows, highs, n: int, rng: np.random.Generator) -> tuple[float, float]:
    """Estimate the integral of f over the box [lows, highs] from n uniform samples.

    f receives an array of shape (n, d). Returns (estimate, standard error).
    """
    lows, highs = np.atleast_1d(np.asarray(lows, dtype=float)), np.atleast_1d(np.asarray(highs, dtype=float))
    volume = float(np.prod(highs - lows))
    pts = lows + (highs - lows) * rng.random((n, lows.size))
    vals = volume * np.asarray(f(pts), dtype=float)
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(n))

"""Functions, logs and summation helpers from chapter 2.1 (Functions, algebra, and notation)."""
from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence


def compose(g: Callable[[float], float], f: Callable[[float], float]) -> Callable[[float], float]:
    """Return the composition g after f, the function x -> g(f(x))."""
    return lambda x: g(f(x))


def invert_increasing(f: Callable[[float], float], y: float, lo: float, hi: float,
                      tol: float = 1e-12, max_iter: int = 200) -> float:
    """Find x in [lo, hi] with f(x) = y, for f continuous and increasing, by bisection."""
    if not f(lo) <= y <= f(hi):
        raise ValueError("y must lie between f(lo) and f(hi)")
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        if f(mid) < y:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


def sigmoid(z: float) -> float:
    """The logistic function 1 / (1 + e^(-z)), written so it never overflows."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)          # z < 0, so e^z <= 1 cannot overflow
    return ez / (1.0 + ez)


def logit(p: float) -> float:
    """Inverse of the sigmoid: ln(p / (1 - p)) for 0 < p < 1."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be strictly between 0 and 1")
    return math.log(p / (1.0 - p))


def summation(f: Callable[[int], float], start: int, stop: int) -> float:
    """Sigma notation: f(start) + f(start + 1) + ... + f(stop), inclusive. Empty sum is 0."""
    total = 0.0
    for i in range(start, stop + 1):
        total += f(i)
    return total


def product(f: Callable[[int], float], start: int, stop: int) -> float:
    """Pi notation: f(start) * ... * f(stop), inclusive. Empty product is 1."""
    total = 1.0
    for i in range(start, stop + 1):
        total *= f(i)
    return total


def log_likelihood(probs: Iterable[float]) -> float:
    """Sum of natural logs: ln(p1 * p2 * ... * pn) computed without forming the product."""
    return sum(math.log(p) for p in probs)


def mean(xs: Sequence[float]) -> float:
    """(1/n) * sum of x_i."""
    if not xs:
        raise ValueError("mean of an empty sequence is undefined")
    return sum(xs) / len(xs)


def solve_quadratic(a: float, b: float, c: float) -> tuple[float, ...]:
    """Real roots of a x^2 + b x + c = 0 (a != 0), smallest first."""
    if a == 0:
        raise ValueError("a must be nonzero")
    disc = b * b - 4 * a * c
    if disc < 0:
        return ()
    if disc == 0:
        return (-b / (2 * a),)
    r = math.sqrt(disc)
    return tuple(sorted(((-b - r) / (2 * a), (-b + r) / (2 * a))))

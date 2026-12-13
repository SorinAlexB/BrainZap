"""Reference solutions for the chapter 1.7 exercises.

Exercise 1. (a) sign 0, exponent 10000010 = 130, 130 - 127 = 3, significand
1.011 (binary) = 1 + 1/4 + 1/8 = 1.375, value 1.375 * 8 = 11.0.
(b) 0.75 = 1.1 (binary) * 2^-1: sign 0, exponent -1 + 15 = 14 = 01110, fraction
1000000000: 0 01110 1000000000. -2.0 = -1.0 * 2^1: 1 10000 0000000000.

Exercise 2. ulp(1.0) = 2^-52 ~ 2.22e-16 (machine epsilon). ulp(1e16) = 2.0,
because 1e16 lies between 2^53 and 2^54, where the spacing is 2^(53 - 52) = 2.
1e16 + 1 lies exactly halfway between 1e16 and 1e16 + 2; round half to even
keeps 1e16 (its last significand bit is 0).

Exercise 3. With b = 1e8, sqrt(b^2 - 4ac) is within about 2e-8 of b, so
-b + sqrt(...) subtracts two nearly equal numbers of size 1e8 and keeps only
the rounding noise. Choosing the sign so that b and the root add (never
subtract) gives one accurate root q/a; the other follows from Vieta's formula
x1 * x2 = c/a, so x2 = c/q.

Exercise 5(a). log sigma(z) = -log(1 + e^-z). For z >= 0 that is
-log1p(e^-z), fine since e^-z <= 1. For z < 0, multiply inside by e^z / e^z:
1 + e^-z = e^-z (1 + e^z), so log sigma(z) = z - log1p(e^z). Both cases are
min(z, 0) - log1p(e^-|z|), and the exponent is never positive, so it cannot overflow.
"""
from __future__ import annotations

import math
import struct
from typing import Iterable

import numpy as np


def next_up(x: float) -> float:
    """Smallest float64 greater than a positive finite x."""
    if not (x > 0 and math.isfinite(x)):
        raise ValueError("x must be positive and finite")
    bits = struct.unpack(">Q", struct.pack(">d", x))[0]
    return struct.unpack(">d", struct.pack(">Q", bits + 1))[0]


def ulp(x: float) -> float:
    """Gap between x and the next float64 above it."""
    return next_up(x) - x


def quadratic_roots_naive(a: float, b: float, c: float) -> tuple[float, float]:
    d = math.sqrt(b * b - 4 * a * c)
    return (-b + d) / (2 * a), (-b - d) / (2 * a)


def quadratic_roots(a: float, b: float, c: float) -> tuple[float, float]:
    """Both real roots, sorted, without catastrophic cancellation."""
    d = math.sqrt(b * b - 4 * a * c)
    q = -(b + math.copysign(d, b)) / 2
    return tuple(sorted((q / a, c / q)))


def welford_var(xs: Iterable[float]) -> float:
    """Population variance in one pass (Welford 1962)."""
    n, mean, m2 = 0, 0.0, 0.0
    for x in xs:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    if n == 0:
        raise ValueError("no data")
    return m2 / n


def log_sigmoid(z: float) -> float:
    """log(1 / (1 + exp(-z))) without overflow."""
    return min(z, 0.0) - math.log1p(math.exp(-abs(z)))


def bce_with_logits(z: float, y: float) -> float:
    """Binary cross-entropy of label y in [0, 1] given logit z, stable for any z."""
    return -(y * log_sigmoid(z) + (1 - y) * log_sigmoid(-z))


def bce_naive(z: float, y: float) -> float:
    """Textbook formula on probabilities; breaks for large |z|."""
    with np.errstate(all="ignore"):
        p = 1 / (1 + np.exp(-np.float64(z)))
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)))

"""Reference solutions for the chapter 2.1 exercises.

Exercise 1. (a) ln(e^3 * e^-1) = ln(e^2) = 2. (b) log2(8 * 32) = log2(8) + log2(32)
= 3 + 5 = 8. (c) ln(sqrt(e)) = ln(e^(1/2)) = 1/2. (d) 3 + 5 + 7 + 9 = 24, or
2 * (4 * 5 / 2) + 4 = 24 using the sum rules. (e) 2^1 * 2^2 * 2^3 = 2^(1+2+3) = 64.

Exercise 2. sigma(-z) = 1 / (1 + e^z). Multiply top and bottom by e^-z:
e^-z / (e^-z + 1). And 1 - sigma(z) = (1 + e^-z - 1) / (1 + e^-z) = e^-z / (1 + e^-z).
The two are equal. For the logit: if p = sigma(z) then 1 - p = sigma(-z), so
logit(1 - p) = -z = -logit(p).

Exercise 3. e^x > 0 for every real x, so 1 + e^x > 1 and s(x) > 0: domain R,
range (0, inf). Solve y = ln(1 + e^x): e^y = 1 + e^x, e^x = e^y - 1,
x = ln(e^y - 1). This needs e^y - 1 > 0, i.e. y > 0, which is exactly the range.

Exercise 4. sum (x_i - m)^2 = sum (x_i^2 - 2 m x_i + m^2)
= sum x_i^2 - 2 m sum x_i + n m^2 = sum x_i^2 - 2 m (n m) + n m^2 = sum x_i^2 - n m^2.
(The shortcut subtracts two large numbers, so it can lose precision in floating
point when the mean is large compared with the spread; see chapter 2.17.)

Exercise 5. (a) eta0 * gamma^t <= eta_min  <=>  t * ln(gamma) <= ln(eta_min / eta0)
<=> t >= ln(eta_min / eta0) / ln(gamma), and the inequality flips because
ln(gamma) < 0. So t = ceil of that ratio (and 0 if eta0 <= eta_min already).
(b) S = 1 + g + ... + g^(T-1); g S = g + ... + g^T; S - g S = 1 - g^T,
so S = (1 - g^T) / (1 - g).
"""
from __future__ import annotations

import math
from typing import Sequence


def hand_answers() -> tuple[float, float, float, float, float]:
    """The five values from exercise 1, in order (a) to (e)."""
    return (2.0, 8.0, 0.5, 24.0, 64.0)


def softplus(x: float) -> float:
    """ln(1 + e^x), computed without overflow for large x."""
    if x > 0:
        return x + math.log1p(math.exp(-x))   # ln(1 + e^x) = x + ln(1 + e^-x)
    return math.log1p(math.exp(x))


def softplus_inverse(y: float) -> float:
    """x = ln(e^y - 1), defined for y > 0."""
    if y <= 0:
        raise ValueError("softplus only takes values y > 0")
    if y > 30:
        # e^y overflows for y > ~709; ln(e^y - 1) = y + ln(1 - e^-y)
        return y + math.log(-math.expm1(-y))
    return math.log(math.expm1(y))           # expm1(y) = e^y - 1, accurate for small y


def sum_sq_dev_direct(xs: Sequence[float]) -> float:
    """Sum of (x_i - mean)^2."""
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs)


def sum_sq_dev_shortcut(xs: Sequence[float]) -> float:
    """Sum of x_i^2 minus n * mean^2."""
    n = len(xs)
    m = sum(xs) / n
    return sum(x * x for x in xs) - n * m * m


def steps_to_reach(eta0: float, gamma: float, eta_min: float) -> int:
    """Smallest integer t >= 0 with eta0 * gamma**t <= eta_min, for 0 < gamma < 1."""
    if not 0 < gamma < 1 or eta0 <= 0 or eta_min <= 0:
        raise ValueError("need 0 < gamma < 1 and positive rates")
    if eta0 <= eta_min:
        return 0
    t = math.ceil(math.log(eta_min / eta0) / math.log(gamma))
    # Guard against rounding in the logs putting t one step off.
    while eta0 * gamma ** t > eta_min:
        t += 1
    while t > 0 and eta0 * gamma ** (t - 1) <= eta_min:
        t -= 1
    return t


def geometric_sum(gamma: float, T: int) -> float:
    """sum_{t=0}^{T-1} gamma^t = (1 - gamma^T) / (1 - gamma), for gamma != 1."""
    if gamma == 1:
        return float(T)
    return (1 - gamma ** T) / (1 - gamma)

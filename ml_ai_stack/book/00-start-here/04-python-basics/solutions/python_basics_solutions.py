"""Reference solutions for the chapter 0.4 exercises.

Exercise 1 (predict).
(a) 3 2 -4      17 = 3*5 + 2; floor division rounds -3.4 down to -4.
(b) at ta
(c) [1, 2, 3, 1, 2, 3] 3      `*` repeats a list; the space counts as a character.
(d) [1, 2, 3]   y is another name for the same list.
(e) True False  an int and a float with the same value are equal; a str never equals an int.

Exercise 4 (why not set). A set has no order, so list(set(items)) may return
the values in any order, not in order of first appearance.
"""
from __future__ import annotations


def to_fahrenheit(celsius: float) -> float:
    """F = C * 9/5 + 32."""
    return celsius * 9 / 5 + 32


def hot_days(temps: list[float], threshold: float) -> int:
    """How many values are strictly above the threshold."""
    count = 0
    for t in temps:
        if t > threshold:
            count += 1
    return count


def fizzbuzz(n: int) -> list[str]:
    """FizzBuzz for 1..n. Check 15 first, or multiples of 15 would print Fizz."""
    out = []
    for i in range(1, n + 1):
        if i % 15 == 0:
            out.append("FizzBuzz")
        elif i % 3 == 0:
            out.append("Fizz")
        elif i % 5 == 0:
            out.append("Buzz")
        else:
            out.append(str(i))
    return out


def dedupe(items: list) -> list:
    """Keep the first appearance of each value, in order."""
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def running_mean(xs: list[float]) -> list[float]:
    """Mean of each prefix, using one running total."""
    out = []
    total = 0.0
    for i, x in enumerate(xs):
        total += x
        out.append(total / (i + 1))
    return out


def transpose(m: list[list[float]]) -> list[list[float]]:
    """Rows become columns."""
    if not m:
        return []
    return [[row[j] for row in m] for j in range(len(m[0]))]


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Matrix product: result[i][j] = sum over k of a[i][k] * b[k][j]."""
    if not a or not b or len(a[0]) != len(b):
        raise ValueError("inner sizes do not match")
    n, inner, p = len(a), len(b), len(b[0])
    result = []
    for i in range(n):
        row = []
        for j in range(p):
            total = 0
            for k in range(inner):
                total += a[i][k] * b[k][j]
            row.append(total)
        result.append(row)
    return result

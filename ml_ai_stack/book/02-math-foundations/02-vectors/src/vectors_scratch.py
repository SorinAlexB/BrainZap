"""Vector operations on plain Python lists, from chapter 2.2 (Vectors)."""
from __future__ import annotations

import math
from typing import Sequence

Vector = list[float]


def _check_same_length(a: Sequence[float], b: Sequence[float]) -> None:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")


def add(a: Sequence[float], b: Sequence[float]) -> Vector:
    """Componentwise sum a + b."""
    _check_same_length(a, b)
    return [x + y for x, y in zip(a, b)]


def subtract(a: Sequence[float], b: Sequence[float]) -> Vector:
    """Componentwise difference a - b."""
    _check_same_length(a, b)
    return [x - y for x, y in zip(a, b)]


def scale(c: float, a: Sequence[float]) -> Vector:
    """Scalar multiple c * a."""
    return [c * x for x in a]


def linear_combination(coeffs: Sequence[float], vectors: Sequence[Sequence[float]]) -> Vector:
    """c1*v1 + c2*v2 + ... + ck*vk."""
    if len(coeffs) != len(vectors) or not vectors:
        raise ValueError("need one coefficient per vector, and at least one vector")
    out = [0.0] * len(vectors[0])
    for c, v in zip(coeffs, vectors):
        out = add(out, scale(c, v))
    return out


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product: sum of a_i * b_i."""
    _check_same_length(a, b)
    return sum(x * y for x, y in zip(a, b))


def norm(a: Sequence[float]) -> float:
    """Euclidean length sqrt(a . a)."""
    return math.sqrt(dot(a, a))


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance ||a - b||."""
    return norm(subtract(a, b))


def normalize(a: Sequence[float]) -> Vector:
    """Unit vector a / ||a|| in the direction of a."""
    n = norm(a)
    if n == 0:
        raise ValueError("the zero vector has no direction")
    return scale(1.0 / n, a)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """a . b / (||a|| ||b||), the cosine of the angle between a and b."""
    na, nb = norm(a), norm(b)
    if na == 0 or nb == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    c = dot(a, b) / (na * nb)
    return max(-1.0, min(1.0, c))   # clamp rounding error so acos never fails


def angle_degrees(a: Sequence[float], b: Sequence[float]) -> float:
    """Angle between a and b in degrees, in [0, 180]."""
    return math.degrees(math.acos(cosine_similarity(a, b)))

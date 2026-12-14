"""Reference solutions for the chapter 2.2 exercises.

Exercise 1. ||u|| = sqrt(1 + 4 + 4) = 3. u . v = 2 + 0 - 2 = 0, so u and v are
orthogonal. u - v = (-1, 2, 3), distance sqrt(1 + 4 + 9) = sqrt(14) ~ 3.742.
Unit vector u / 3 = (1/3, 2/3, 2/3).

Exercise 2. ||x + y||^2 = (x + y).(x + y) = x.x + x.y + y.x + y.y
= ||x||^2 + 2 x.y + ||y||^2. If x.y = 0 this is ||x||^2 + ||y||^2: Pythagoras in
any dimension. Replacing y by -y gives ||x - y||^2 = ||x||^2 - 2 x.y + ||y||^2, and
for unit vectors x.y = cos(theta), so ||x - y||^2 = 2 - 2 cos(theta).

Exercise 5. sum ||(x_i - m) + (m - c)||^2
= sum ||x_i - m||^2 + 2 (m - c) . sum (x_i - m) + n ||m - c||^2, and the middle
sum is the zero vector. The last term is >= 0 and is 0 only for c = m.
"""
from __future__ import annotations

import math
from typing import Sequence

from vectors_scratch import add, cosine_similarity, distance, dot, scale, subtract


def hand_answers() -> dict:
    """Exercise 1 answers."""
    return {"norm_u": 3.0, "dot": 0.0, "distance": math.sqrt(14),
            "unit_u": [1 / 3, 2 / 3, 2 / 3], "orthogonal": True}


def nearest_neighbors(query: Sequence[float], vectors: Sequence[Sequence[float]],
                      k: int, metric: str = "euclidean") -> list[int]:
    """Indices of the k vectors nearest to query, best first."""
    if metric == "euclidean":
        keyed = [(distance(query, v), i) for i, v in enumerate(vectors)]
    elif metric == "cosine":
        keyed = [(-cosine_similarity(query, v), i) for i, v in enumerate(vectors)]
    else:
        raise ValueError("metric must be 'euclidean' or 'cosine'")
    keyed.sort()
    return [i for _, i in keyed[:k]]


def project_onto_line(x: Sequence[float], u: Sequence[float]) -> list[float]:
    """Orthogonal projection of x onto the line spanned by nonzero u."""
    uu = dot(u, u)
    if uu == 0:
        raise ValueError("u must be nonzero")
    return scale(dot(x, u) / uu, u)


def centroid(points: Sequence[Sequence[float]]) -> list[float]:
    """Componentwise mean of the points."""
    if not points:
        raise ValueError("need at least one point")
    total = [0.0] * len(points[0])
    for p in points:
        total = add(total, p)
    return scale(1.0 / len(points), total)


def sum_sq_dist(points: Sequence[Sequence[float]], c: Sequence[float]) -> float:
    """Sum of squared Euclidean distances from each point to c."""
    return sum(dot(subtract(p, c), subtract(p, c)) for p in points)

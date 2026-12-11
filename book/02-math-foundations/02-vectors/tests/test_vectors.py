import math

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from vectors_scratch import (add, angle_degrees, cosine_similarity, distance, dot,
                             linear_combination, norm, normalize, scale, subtract)
from vectors_solutions import (centroid, hand_answers, nearest_neighbors,
                               project_onto_line, sum_sq_dist)

rng = np.random.default_rng(42)


def test_basic_ops_match_numpy():
    for n in (1, 2, 5, 50):
        a, b = rng.normal(size=n), rng.normal(size=n)
        assert np.allclose(add(list(a), list(b)), a + b)
        assert np.allclose(subtract(list(a), list(b)), a - b)
        assert np.allclose(scale(-2.5, list(a)), -2.5 * a)
        assert dot(list(a), list(b)) == pytest.approx(float(a @ b))
        assert norm(list(a)) == pytest.approx(float(np.linalg.norm(a)))
        assert distance(list(a), list(b)) == pytest.approx(float(np.linalg.norm(a - b)))


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        dot([1, 2], [1, 2, 3])


def test_linear_combination():
    assert linear_combination([2, 3], [[1, 0], [0, 1]]) == [2.0, 3.0]
    vs = rng.normal(size=(4, 6))
    cs = rng.normal(size=4)
    assert np.allclose(linear_combination(list(cs), [list(v) for v in vs]), cs @ vs)


def test_worked_example():
    assert norm([3, 4]) == 5.0
    assert cosine_similarity([3, 4], [4, 3]) == pytest.approx(0.96)
    assert angle_degrees([3, 4], [4, 3]) == pytest.approx(math.degrees(math.acos(0.96)))
    assert angle_degrees([1, 0], [0, 1]) == pytest.approx(90.0)
    assert angle_degrees([1, 0], [-2, 0]) == pytest.approx(180.0)


def test_normalize_and_cosine_properties():
    for _ in range(100):
        a, b = rng.normal(size=7), rng.normal(size=7)
        u = normalize(list(a))
        assert norm(u) == pytest.approx(1.0)
        c = cosine_similarity(list(a), list(b))
        assert -1.0 <= c <= 1.0
        assert cosine_similarity(scale(3.0, list(a)), list(b)) == pytest.approx(c)
        # Cauchy-Schwarz
        assert abs(dot(list(a), list(b))) <= norm(list(a)) * norm(list(b)) + 1e-12
        # ||x - y||^2 = 2 - 2 cos for unit vectors
        ub = normalize(list(b))
        assert distance(u, ub) ** 2 == pytest.approx(2 - 2 * cosine_similarity(u, ub))
    with pytest.raises(ValueError):
        normalize([0.0, 0.0])
    with pytest.raises(ValueError):
        cosine_similarity([0.0, 0.0], [1.0, 0.0])


def test_cosine_never_exceeds_one_for_self():
    for _ in range(500):
        a = list(rng.random(5))
        assert cosine_similarity(a, a) <= 1.0
        assert angle_degrees(a, a) == pytest.approx(0.0, abs=1e-5)


def test_hand_answers():
    u, v = [1, 2, 2], [2, 0, -1]
    h = hand_answers()
    assert h["norm_u"] == norm(u) and h["dot"] == dot(u, v)
    assert h["distance"] == pytest.approx(distance(u, v))
    assert np.allclose(h["unit_u"], normalize(u))
    assert h["orthogonal"] == (dot(u, v) == 0)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_nearest_neighbors_matches_sklearn(metric):
    X = rng.normal(size=(60, 5))
    q = rng.normal(size=5)
    ours = nearest_neighbors(list(q), [list(x) for x in X], k=5, metric=metric)
    nn = NearestNeighbors(n_neighbors=5, metric=metric).fit(X)
    ref = nn.kneighbors(q[None, :], return_distance=False)[0]
    assert ours == list(ref)
    with pytest.raises(ValueError):
        nearest_neighbors(list(q), [list(x) for x in X], k=1, metric="manhattan")


def test_projection_onto_line():
    for _ in range(50):
        x, u = rng.normal(size=4), rng.normal(size=4)
        p = project_onto_line(list(x), list(u))
        assert dot(subtract(list(x), p), list(u)) == pytest.approx(0.0, abs=1e-10)
        assert np.allclose(project_onto_line(p, list(u)), p)
        assert np.allclose(p, (x @ u) / (u @ u) * u)


def test_centroid_identity_and_minimality():
    pts = [list(p) for p in rng.normal(size=(30, 3))]
    m = centroid(pts)
    assert np.allclose(m, np.mean(pts, axis=0))
    for _ in range(20):
        c = list(rng.normal(size=3))
        lhs = sum_sq_dist(pts, c)
        rhs = sum_sq_dist(pts, m) + len(pts) * distance(m, c) ** 2
        assert lhs == pytest.approx(rhs)
        assert lhs >= sum_sq_dist(pts, m)

"""Tests for chapter 13.18's cohort retention code."""
import numpy as np
import pytest

from cohort_retention import (cohort_triangle, diagonal_sums, mau, retention_triangle, simulate_activity)

N = 8


@pytest.fixture(scope="module")
def sim():
    cohort_of, active = simulate_activity(N, seed=0)
    return cohort_of, active, cohort_triangle(cohort_of, active, N)


def test_diagonal_sums_equal_mau(sim):
    cohort_of, active, counts = sim
    assert diagonal_sums(counts) == [float(x) for x in mau(active, N)]


def test_triangle_shape_and_cohort_sizes(sim):
    _, _, counts = sim
    assert counts.shape == (N, N)
    assert [int(counts[c, 0]) for c in range(N)] == [3000 + 600 * c for c in range(N)]
    for c in range(N):
        assert np.isnan(counts[c, N - c:]).all() and not np.isnan(counts[c, :N - c]).any()
        row = counts[c, :N - c]
        assert (np.diff(row) <= 0).all()                      # nobody returns after leaving


def test_retention_starts_at_one_and_later_cohorts_retain_worse(sim):
    _, _, counts = sim
    ret = retention_triangle(counts)
    assert np.allclose(ret[:, 0], 1.0)
    month1 = [ret[c, 1] for c in range(N - 1)]
    assert all(b < a for a, b in zip(month1, month1[1:]))      # each cohort keeps fewer than the one before
    assert month1[0] == pytest.approx(0.85, abs=0.02)


def test_mau_can_be_flat_while_retention_falls():
    cohort_of, active = simulate_activity(12, seed=0)
    users = mau(active, 12)
    counts = cohort_triangle(cohort_of, active, 12)
    ret = retention_triangle(counts)
    tail = users[8:]
    assert max(tail) / min(tail) < 1.03                        # flat within 3 percent
    assert ret[10, 1] < 0.6 * ret[0, 1]                        # month-1 retention nearly halved


def test_deterministic_and_seed_changes_result():
    a = simulate_activity(5, seed=1)
    b = simulate_activity(5, seed=1)
    c = simulate_activity(5, seed=2)
    assert a == b and a != c

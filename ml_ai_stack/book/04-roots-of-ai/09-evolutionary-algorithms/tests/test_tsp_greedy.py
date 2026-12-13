"""Tests for chapter 4.9's greedy TSP tools."""
import itertools
import math

import numpy as np
import pytest

from tsp_greedy import (brute_force_optimum, distance_matrix, nearest_neighbour_tour, random_cities,
                        restarts_nn, tour_length, two_opt)


def test_tour_length_of_a_square():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    D = distance_matrix(pts)
    assert tour_length(D, [0, 1, 2, 3]) == pytest.approx(4.0)
    assert tour_length(D, [0, 2, 1, 3]) == pytest.approx(2 + 2 * math.sqrt(2))
    assert np.allclose(D, D.T) and np.all(np.diag(D) == 0)


def test_tours_are_permutations():
    D = distance_matrix(random_cities(12, 3))
    t = nearest_neighbour_tour(D, 5)
    assert t[0] == 5 and sorted(t) == list(range(12))
    assert sorted(two_opt(D, t)) == list(range(12))
    best, length = restarts_nn(D, 7, 1, improve=True)
    assert sorted(best) == list(range(12)) and length == pytest.approx(tour_length(D, best))


def test_brute_force_known_instance_and_cross_check():
    # five points on a line at 0, 1, 2, 3, 4: the best closed tour goes out and back, length 8
    D = distance_matrix(np.array([[x, 0.0] for x in range(5)]))
    assert brute_force_optimum(D) == pytest.approx(8.0)
    D = distance_matrix(random_cities(7, 2))
    slow = min(tour_length(D, [0, *p]) for p in itertools.permutations(range(1, 7)))
    assert brute_force_optimum(D) == pytest.approx(slow)


def test_two_opt_never_lengthens_and_reaches_a_local_optimum():
    for seed in range(10):
        D = distance_matrix(random_cities(10, seed))
        t = nearest_neighbour_tour(D, 0)
        better = two_opt(D, t)
        assert tour_length(D, better) <= tour_length(D, t) + 1e-12
        n = len(better)
        for i in range(n - 1):
            for j in range(i + 2, n):
                a, b, c, d = better[i], better[i + 1], better[j], better[(j + 1) % n]
                if a != d:
                    assert D[a, c] + D[b, d] >= D[a, b] + D[c, d] - 1e-9


def test_more_restarts_never_increase_the_best_length():
    for seed in range(5):
        D = distance_matrix(random_cities(10, seed))
        for improve in (False, True):
            lengths = [restarts_nn(D, k, seed, improve)[1] for k in (1, 2, 5, 20, 100)]
            assert all(b <= a + 1e-12 for a, b in zip(lengths, lengths[1:]))


def test_heuristics_are_never_better_than_the_optimum():
    for seed in range(5):
        D = distance_matrix(random_cities(8, seed))
        opt = brute_force_optimum(D)
        for improve in (False, True):
            assert restarts_nn(D, 30, seed, improve)[1] >= opt - 1e-9
        assert tour_length(D, two_opt(D, nearest_neighbour_tour(D, 0))) >= opt - 1e-9

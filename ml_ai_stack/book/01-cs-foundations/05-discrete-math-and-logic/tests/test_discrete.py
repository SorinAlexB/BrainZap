import itertools
import math
import random

import numpy as np
import pytest
from sklearn.preprocessing import PolynomialFeatures

from discrete_logic import (birthday_collision, cartesian, combinations_count, equivalent,
                            factorial, implies, is_tautology, jaccard, permutations_count,
                            power_set, truth_table)
from discrete_solutions import (job_schedules, k_subsets, multisets_count, n_poly_features,
                                satisfying_assignments, union_size_3)


def test_power_set():
    for n in range(8):
        ps = power_set(range(n))
        assert len(ps) == 2**n == len(set(ps))
        ref = {frozenset(c) for k in range(n + 1) for c in itertools.combinations(range(n), k)}
        assert set(ps) == ref


def test_cartesian_and_jaccard():
    assert cartesian([1, 2], "ab") == list(itertools.product([1, 2], "ab"))
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5
    assert jaccard(set(), set()) == 1.0 and jaccard({1}, {2}) == 0.0


def test_counting_matches_math():
    for n in range(25):
        assert factorial(n) == math.factorial(n)
        for k in range(-1, n + 2):
            expected_c = math.comb(n, k) if k >= 0 else 0
            expected_p = math.perm(n, k) if k >= 0 else 0
            assert combinations_count(n, k) == expected_c
            assert permutations_count(n, k) == expected_p
    with pytest.raises(ValueError):
        factorial(-1)


def test_birthday():
    assert birthday_collision(23, 365) == pytest.approx(0.5072972, abs=1e-6)
    assert birthday_collision(1, 365) == 0.0
    assert birthday_collision(366, 365) == 1.0
    rng = np.random.default_rng(0)
    trials = rng.integers(0, 50, size=(20_000, 8))
    sim = np.mean([len(set(row)) < 8 for row in trials])
    assert sim == pytest.approx(birthday_collision(8, 50), abs=0.015)


def test_logic_laws():
    assert [out for _, out in truth_table(implies)] == [True, True, False, True]
    assert equivalent(lambda p, q: not (p or q), lambda p, q: (not p) and (not q))
    assert not equivalent(lambda p, q: not (p and q), lambda p, q: (not p) and (not q))
    assert is_tautology(lambda p, q: implies(p and q, p))
    assert not is_tautology(lambda p, q: implies(p, p and q))
    assert len(truth_table(lambda a, b, c, d: a)) == 16


def test_quantifier_negation():
    rng = random.Random(0)
    for _ in range(200):
        xs = [rng.random() < 0.8 for _ in range(rng.randint(0, 5))]
        assert (not all(xs)) == any(not x for x in xs)
        assert (not any(xs)) == all(not x for x in xs)


def test_union_size_3():
    rng = random.Random(1)
    for _ in range(200):
        a, b, c = ({rng.randint(0, 20) for _ in range(rng.randint(0, 12))} for _ in range(3))
        assert union_size_3(a, b, c) == len(a | b | c)


def test_multisets_and_poly_features():
    for k in range(0, 5):
        for d in range(0, 6):
            brute = len(list(itertools.combinations_with_replacement(range(k), d)))
            assert multisets_count(k, d) == brute
    X = np.zeros((2, 4))
    for d in range(1, 5):
        assert n_poly_features(4, d) == PolynomialFeatures(degree=d).fit(X).n_output_features_
        assert n_poly_features(4, d) == math.comb(4 + d, d)
    assert n_poly_features(100, 3) == 176_851


def test_satisfiability():
    assert job_schedules() == [(True, True, False)]
    assert satisfying_assignments(lambda p: p and not p, 1) == []
    assert len(satisfying_assignments(lambda a, b, c: a or b or c, 3)) == 7


def test_k_subsets():
    for n in range(8):
        items = list(range(n))
        for k in range(n + 2):
            ours = sorted(k_subsets(items, k))
            assert ours == sorted(itertools.combinations(items, k))
            assert len(ours) == math.comb(n, k)
    assert sum(math.comb(10, k) for k in range(11)) == 2**10

import math
import random

import pytest

from bigo import binary_search, count_duplicate_pairs, linear_search
from bigo_solutions import estimate_exponent, has_duplicates, two_sum


@pytest.mark.parametrize("n", [1, 2, 7, 100, 1023, 1024, 5000])
def test_linear_search_worst_case_is_n(n):
    assert linear_search(list(range(n)), -1) == (-1, n)


def test_linear_search_finds_first_match():
    assert linear_search([5, 3, 5], 5) == (0, 1)
    assert linear_search([5, 3, 5], 3) == (1, 2)


@pytest.mark.parametrize("n", [1, 2, 7, 100, 1023, 1024, 5000])
def test_binary_search_bound(n):
    data = list(range(n))
    for target in (-1, n, n // 2, 0, n - 1):
        _, steps = binary_search(data, target)
        assert steps <= math.floor(math.log2(n)) + 1


def test_binary_search_agrees_with_list_index():
    rng = random.Random(0)
    data = sorted(rng.sample(range(10_000), 500))
    for target in rng.sample(range(10_000), 300):
        idx, _ = binary_search(data, target)
        expected = data.index(target) if target in data else -1
        assert idx == expected


def test_binary_search_empty():
    assert binary_search([], 3) == (-1, 0)


@pytest.mark.parametrize("n", [0, 1, 2, 10, 101])
def test_pair_count_formula(n):
    assert count_duplicate_pairs(list(range(n)))[1] == n * (n - 1) // 2


def test_duplicate_pairs_counted():
    assert count_duplicate_pairs([1, 1, 1, 2])[0] == 3  # three equal pairs among the 1s


def test_has_duplicates_matches_brute_force():
    rng = random.Random(1)
    for _ in range(200):
        items = [rng.randint(0, 30) for _ in range(rng.randint(0, 20))]
        assert has_duplicates(items) == (count_duplicate_pairs(items)[0] > 0)


def test_two_sum():
    assert two_sum([2, 7, 11, 15], 9) == (0, 1)
    assert two_sum([3, 3], 6) == (0, 1)
    assert two_sum([1, 2, 3], 7) is None
    rng = random.Random(2)
    for _ in range(200):
        nums = [rng.randint(-20, 20) for _ in range(rng.randint(0, 15))]
        target = rng.randint(-40, 40)
        res = two_sum(nums, target)
        brute = any(nums[i] + nums[j] == target for i in range(len(nums)) for j in range(i + 1, len(nums)))
        assert (res is not None) == brute
        if res:
            i, j = res
            assert i < j and nums[i] + nums[j] == target


def test_estimate_exponent_quadratic_and_linear():
    sizes = [100, 200, 400, 800]
    pair_steps = [count_duplicate_pairs(list(range(n)))[1] for n in sizes]
    assert estimate_exponent(sizes, pair_steps) == pytest.approx(2, abs=0.02)
    lin_steps = [linear_search(list(range(n)), -1)[1] for n in sizes]
    assert estimate_exponent(sizes, lin_steps) == pytest.approx(1, abs=1e-9)


def test_estimate_exponent_rejects_bad_input():
    with pytest.raises(ValueError):
        estimate_exponent([10], [1.0])


def test_estimate_exponent_rejects_equal_sizes():
    with pytest.raises(ValueError):
        estimate_exponent([10, 10, 10], [1.0, 2.0, 3.0])

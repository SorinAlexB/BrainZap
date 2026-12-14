import math
import random

import pytest
from scipy.stats import kendalltau

from sorting_scratch import (binary_search_rec, depth, factorial, insertion_sort,
                             merge, merge_sort, quicksort)
from sorting_solutions import (count_inversions, kendall_tau, nested_sum,
                               nested_sum_iter, quickselect)


def test_factorial():
    assert [factorial(n) for n in range(6)] == [1, 1, 2, 6, 24, 120]
    assert factorial(30) == math.factorial(30)
    with pytest.raises(ValueError):
        factorial(-1)


def test_recursion_limit():
    assert depth(500) == 500
    with pytest.raises(RecursionError):
        depth(100_000)


def test_binary_search_rec():
    rng = random.Random(0)
    data = sorted(rng.sample(range(1000), 200))
    for t in range(-5, 1005):
        idx = binary_search_rec(data, t)
        assert idx == (data.index(t) if t in data else -1)
    assert binary_search_rec([], 1) == -1


@pytest.mark.parametrize("sorter", [
    lambda a: insertion_sort(a)[0],
    lambda a: merge_sort(a)[0],
    lambda a: quicksort(a)[0],
    lambda a: quicksort(a, random.Random(3))[0],
])
def test_sorts_match_sorted(sorter):
    rng = random.Random(1)
    for n in [0, 1, 2, 3, 10, 101]:
        data = [rng.randint(-20, 20) for _ in range(n)]
        assert sorter(data) == sorted(data)
    assert sorter([3.5, -1.0, 2.25]) == [-1.0, 2.25, 3.5]


def test_merge_comparisons_at_most_n_minus_1():
    rng = random.Random(2)
    for _ in range(100):
        a = sorted(rng.randint(0, 9) for _ in range(rng.randint(0, 10)))
        b = sorted(rng.randint(0, 9) for _ in range(rng.randint(0, 10)))
        out, comps = merge(a, b)
        assert out == sorted(a + b)
        assert comps <= max(len(a) + len(b) - 1, 0)


def test_merge_sort_comparisons_bounds():
    rng = random.Random(4)
    for n in [2, 7, 64, 1000]:
        data = [rng.random() for _ in range(n)]
        comps = merge_sort(data)[1]
        lower = math.ceil(math.lgamma(n + 1) / math.log(2))
        k = math.ceil(math.log2(n))
        upper = n * k - 2**k + 1          # worst case of top-down merge sort
        assert comps <= upper
        # log2(n!) bounds the worst case; on large random inputs merge sort lands close to it
        if n >= 64:
            assert lower * 0.95 <= comps


def test_insertion_and_quicksort_worst_cases():
    n = 300
    assert insertion_sort(list(range(n, 0, -1)))[1] == n * (n - 1) // 2
    assert insertion_sort(list(range(n)))[1] == n - 1
    assert quicksort(list(range(n)))[1] == n * (n - 1) // 2


def test_merge_sort_is_stable():
    class K:
        def __init__(self, key, tag):
            self.key, self.tag = key, tag

        def __le__(self, other):
            return self.key <= other.key

    rng = random.Random(5)
    items = [K(rng.randint(0, 5), i) for i in range(200)]
    out = merge_sort(items)[0]
    expected = sorted(items, key=lambda k: k.key)      # sorted() is stable
    assert [k.tag for k in out] == [k.tag for k in expected]


def test_nested_sum():
    assert nested_sum([1, [2, [3, 4]], 5]) == 15 == nested_sum_iter([1, [2, [3, 4]], 5])
    assert nested_sum([]) == 0 == nested_sum_iter([])
    deep = 1
    for _ in range(10_000):
        deep = [deep, 1]
    assert nested_sum_iter(deep) == 10_001
    with pytest.raises(RecursionError):
        nested_sum(deep)


def test_count_inversions():
    rng = random.Random(6)
    for n in [0, 1, 2, 5, 50, 200]:
        a = [rng.randint(0, 30) for _ in range(n)]
        brute = sum(a[i] > a[j] for i in range(n) for j in range(i + 1, n))
        assert count_inversions(a) == brute
    assert count_inversions(list(range(100, 0, -1))) == 100 * 99 // 2


def test_quickselect():
    rng = random.Random(7)
    for _ in range(50):
        a = [rng.randint(0, 20) for _ in range(rng.randint(1, 60))]
        s = sorted(a)
        for k in range(len(a)):
            assert quickselect(a, k, random.Random(k)) == s[k]
    with pytest.raises(IndexError):
        quickselect([1, 2], 2)


def test_kendall_tau_matches_scipy():
    rng = random.Random(8)
    for n in [2, 10, 300]:
        x = rng.sample(range(10_000), n)
        y = rng.sample(range(10_000), n)
        assert kendall_tau(x, y) == pytest.approx(kendalltau(x, y).statistic, abs=1e-12)
    assert kendall_tau([1, 2, 3], [10, 20, 30]) == 1.0
    assert kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0


def test_random_pivot_quicksort_matches_expected_comparisons():
    n = 200
    h_n = sum(1 / k for k in range(1, n + 1))
    expected = 2 * (n + 1) * h_n - 4 * n
    data = list(range(n))
    random.Random(0).shuffle(data)
    mean = sum(quicksort(data, random.Random(s))[1] for s in range(200)) / 200
    assert mean == pytest.approx(expected, rel=0.03)

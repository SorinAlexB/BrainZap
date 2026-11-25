import heapq
import random
from collections import deque

import pytest

from dstructs import DynamicArray, HashMap, LinkedQueue, MinHeap, top_k
from dstructs_solutions import (LRUCache, RunningMedian, balanced, growth_copies,
                                merge_sorted)


@pytest.mark.parametrize("n", [1, 2, 3, 17, 1000, 4097])
def test_dynamic_array_amortized_copies(n):
    a = DynamicArray()
    for i in range(n):
        a.append(i)
    assert len(a) == n and [a[i] for i in range(n)] == list(range(n))
    assert a.copies < 2 * n
    assert n <= a.capacity < 2 * n


def test_dynamic_array_index_error():
    a = DynamicArray()
    a.append(1)
    with pytest.raises(IndexError):
        a[1]


def test_linked_queue_matches_deque():
    rng = random.Random(0)
    q, ref = LinkedQueue(), deque()
    for _ in range(2000):
        if ref and rng.random() < 0.4:
            assert q.pop() == ref.popleft()
        else:
            x = rng.random()
            q.push(x)
            ref.append(x)
        assert len(q) == len(ref)
    with pytest.raises(IndexError):
        LinkedQueue().pop()


def test_hashmap_matches_dict():
    rng = random.Random(1)
    h, ref = HashMap(), {}
    for _ in range(5000):
        k = rng.randint(0, 300)
        op = rng.random()
        if op < 0.6:
            h[k] = ref[k] = rng.random()
        elif op < 0.8 and k in ref:
            del h[k]
            del ref[k]
        assert (k in h) == (k in ref)
    assert dict(h.items()) == ref
    assert len(h) == len(ref)
    assert len(h) / h.n_buckets <= h.max_load
    with pytest.raises(KeyError):
        h[-1]


def test_hashmap_string_keys_and_overwrite():
    h = HashMap()
    h["a"] = 1
    h["a"] = 2
    assert len(h) == 1 and h["a"] == 2


def test_minheap_sorts_and_keeps_invariant():
    rng = random.Random(2)
    data = [rng.randint(-50, 50) for _ in range(500)]
    heap = MinHeap(data)
    assert heap.is_valid()
    out = []
    while len(heap):
        out.append(heap.pop())
        assert heap.is_valid()
    assert out == sorted(data)


def test_minheap_push_matches_heapq():
    rng = random.Random(3)
    ours, ref = MinHeap(), []
    for _ in range(1000):
        if ref and rng.random() < 0.3:
            assert ours.pop() == heapq.heappop(ref)
        else:
            x = rng.random()
            ours.push(x)
            heapq.heappush(ref, x)
        if ref:
            assert ours.peek() == ref[0]


def test_minheap_empty():
    with pytest.raises(IndexError):
        MinHeap().pop()


@pytest.mark.parametrize("k", [0, 1, 5, 100, 1000])
def test_top_k_matches_nlargest(k):
    rng = random.Random(k)
    data = [rng.randint(0, 100) for _ in range(300)]
    assert top_k(data, k) == heapq.nlargest(k, data)


@pytest.mark.parametrize("text,expected", [
    ("", True), ("f(x[0]) {}", True), ("(]", False), ("((", False),
    ("))", False), ("{[()()]}", True), ("a)b(", False)])
def test_balanced(text, expected):
    assert balanced(text) == expected


def test_growth_copies_linear():
    for n in [10, 1000, 100_000]:
        assert growth_copies(n, 1.5) < 3 * n
        assert growth_copies(n, 2.0) < 2 * n
    assert growth_copies(1000, 2.0) == 1023


def test_lru_cache():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1          # a is now most recent
    c.put("c", 3)                   # evicts b
    assert c.get("b") is None
    assert c.keys() == ["a", "c"]
    c.put("a", 10)                  # update moves a to the end
    c.put("d", 4)                   # evicts c
    assert c.keys() == ["a", "d"] and c.get("a") == 10
    with pytest.raises(ValueError):
        LRUCache(0)


def test_lru_cache_against_brute_force():
    rng = random.Random(4)
    cap = 5
    c = LRUCache(cap)
    order: list = []    # brute force: list of keys, least recent first
    store = {}
    for _ in range(3000):
        k = rng.randint(0, 12)
        if rng.random() < 0.5:
            got = c.get(k)
            assert got == (store[k] if k in order else None)
            if k in order:
                order.remove(k)
                order.append(k)
        else:
            v = rng.random()
            if k in order:
                order.remove(k)
            elif len(order) == cap:
                del store[order.pop(0)]
            order.append(k)
            store[k] = v
            c.put(k, v)
        assert c.keys() == order


def test_merge_sorted():
    rng = random.Random(5)
    lists = [sorted(rng.randint(0, 99) for _ in range(rng.randint(0, 30))) for _ in range(8)]
    assert merge_sorted(lists) == list(heapq.merge(*lists)) == sorted(sum(lists, []))
    assert merge_sorted([]) == [] and merge_sorted([[], []]) == []


def test_running_median():
    rng = random.Random(6)
    rm, seen = RunningMedian(), []
    for _ in range(500):
        x = rng.randint(-1000, 1000)
        rm.add(x)
        seen.append(x)
        s = sorted(seen)
        m = len(s) // 2
        expected = s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2
        assert rm.median() == expected
    with pytest.raises(ValueError):
        RunningMedian().median()

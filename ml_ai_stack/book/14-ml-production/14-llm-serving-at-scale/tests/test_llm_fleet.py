"""Tests for chapter 14.14: KV memory, batching simulators, autoscaling and the solutions."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from llm_fleet import (continuous_batching, kv_bytes_per_token, make_requests,  # noqa: E402
                       max_concurrent_sequences, queue_autoscale, static_batching)
from llm_fleet_solutions import (autoscale_with_floor, cap_lengths, continuous_with_prefill,  # noqa: E402
                                 gpus_for_concurrency)


def test_kv_memory():
    assert kv_bytes_per_token(32, 8, 128) == 131_072
    assert kv_bytes_per_token(32, 32, 128) == 4 * kv_bytes_per_token(32, 8, 128)   # GQA saves 4x here
    assert max_concurrent_sequences(80, 16, 131_072, 4096) == 112
    assert max_concurrent_sequences(16, 16, 131_072, 4096) == 0


def test_hand_checked_batching():
    reqs = [(0, 1), (0, 10), (0, 1), (2, 1)]
    st = static_batching(reqs, slots=3)
    assert st.finish == [10, 10, 10, 11] and st.steps == 11
    ct = continuous_batching(reqs, slots=3)
    assert ct.finish == [1, 10, 1, 3] and ct.steps == 10
    assert ct.busy_slots == st.busy_slots == 13          # same useful work


def test_continuous_never_slower_than_static_here():
    reqs = make_requests(200, seed=3)
    for slots in (4, 16, 32):
        st, ct = static_batching(reqs, slots), continuous_batching(reqs, slots)
        assert np.median(ct.latencies(reqs)) <= np.median(st.latencies(reqs))
        assert ct.steps <= st.steps and 0 < ct.utilisation(slots) <= 1
        assert all(f >= a + n for f, (a, n) in zip(ct.finish, reqs))


def test_make_requests_is_deterministic_and_sorted():
    a, b = make_requests(50, seed=1), make_requests(50, seed=1)
    assert a == b and [x for x, _ in a] == sorted(x for x, _ in a) and all(n >= 1 for _, n in a)


def test_queue_autoscale_behaviour():
    flat = queue_autoscale([100] * 10, per_replica=50, start=2, cold_start_min=3)
    assert max(flat["queue"]) == 0 and flat["ready"] == [2] * 10
    spike = [100] * 5 + [400] * 10
    fast = queue_autoscale(spike, 50, 2, cold_start_min=1)
    slow = queue_autoscale(spike, 50, 2, cold_start_min=5)
    assert max(slow["queue"]) > max(fast["queue"]) and max(fast["ready"]) >= 8


def test_gpus_for_concurrency():
    kv = 131_072
    assert gpus_for_concurrency(300, 2000, kv, 80, 16) == 2
    assert gpus_for_concurrency(300, 2000, kv // 2, 80, 16) == 1
    with pytest.raises(ValueError):
        gpus_for_concurrency(1, 2000, kv, 16, 16)


def test_warm_floor_beats_reactive():
    traffic = [100] * 10 + [400] * 20 + [100] * 10
    floor = [0] * 10 + [8] * 20 + [0] * 10
    warm = autoscale_with_floor(traffic, 50, 2, 8, floor)
    cold = queue_autoscale(traffic, 50, 2, cold_start_min=8)
    assert max(warm["queue"]) == 0 and warm["replica_minutes"] < cold["replica_minutes"]


def test_cap_and_prefill():
    reqs = make_requests(300, seed=0)
    capped = cap_lengths(reqs, 256)
    assert max(n for _, n in capped) == 256 and len(capped) == len(reqs)
    p99 = lambda r: np.percentile(continuous_batching(r, 32).latencies(r), 99)
    assert p99(capped) <= p99(reqs)
    lat = [np.median(continuous_with_prefill(reqs, 32, p).latencies(reqs)) for p in (0, 10, 40)]
    assert lat[0] < lat[1] < lat[2]
    assert continuous_with_prefill(reqs, 32, 0).finish == continuous_batching(reqs, 32).finish

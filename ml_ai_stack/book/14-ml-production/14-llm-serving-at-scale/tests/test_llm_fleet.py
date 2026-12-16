"""Tests for chapter 14.14: KV memory, batching simulators, autoscaling and the solutions."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from llm_fleet import (LRUPrefixCache, TimedRequest, arithmetic_intensity, continuous_batching,  # noqa: E402
                       cost_per_million_tokens, kv_bytes_per_token, make_prefix_requests, make_requests,
                       make_timed_requests, max_concurrent_sequences, queue_autoscale, route, simulate_server,
                       static_batching, step_time_ms, tensor_parallel_plan)
from llm_fleet_solutions import (autoscale_with_floor, cap_lengths, continuous_with_prefill,  # noqa: E402
                                 gpus_for_concurrency, largest_batch_under_tpot)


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


KV8B = 131_072
H100 = dict(mem_bw_gbs=3350, peak_tflops=990)


def test_roofline_regimes():
    ms, bound = step_time_ms(8, 1, 0, KV8B, **H100)
    assert bound == "memory" and ms == pytest.approx(16e9 / 3350e9 * 1000)       # weights / bandwidth
    ms, bound = step_time_ms(8, 4000, 0, KV8B, **H100)
    assert bound == "compute" and ms == pytest.approx(2 * 8e9 * 4000 / 990e12 * 1000)
    assert arithmetic_intensity(8, 64) == 64 and arithmetic_intensity(70, 1, bytes_per_param=1) == 2
    small, _ = step_time_ms(8, 1, 1000, KV8B, **H100)
    big, _ = step_time_ms(8, 64, 64_000, KV8B, **H100)
    assert 64 / big > 30 / small                                  # batching multiplies throughput


def test_simulate_server_hand_case():
    step = lambda new, kv: 10.0                                   # every pass takes 10 ms
    reqs = [TimedRequest(0.0, 5, 3), TimedRequest(0.0, 5, 1)]
    s = simulate_server(reqs, max_batch=2, step=step)
    assert list(s.ttft) == [10.0, 10.0] and list(s.finish) == [30.0, 10.0]
    assert list(s.tpot) == [10.0, 0.0] and s.tokens == 4
    chunked = simulate_server(reqs, 2, step, mode="chunked", chunk=5)  # second prompt waits one pass
    assert list(chunked.ttft) == [10.0, 20.0]
    dis = simulate_server(reqs, 2, step, mode="disagg", transfer_ms=1.0)
    assert list(dis.ttft) == [10.0, 20.0] and dis.finish[0] == pytest.approx(31.0)


def test_chunking_protects_tpot_and_conserves_tokens():
    step = lambda new, kv: step_time_ms(8, new, kv, KV8B, **H100)[0]
    reqs = make_timed_requests(300, rate_per_s=20, seed=1, mean_prompt=2000)
    stall, chunk = simulate_server(reqs, 128, step), simulate_server(reqs, 128, step, mode="chunked")
    assert stall.tokens == chunk.tokens == sum(r.output for r in reqs)
    assert np.percentile(chunk.tpot, 99) < np.percentile(stall.tpot, 99)
    assert (stall.ttft > 0).all() and (stall.finish >= stall.ttft).all()
    assert 0 <= chunk.goodput(2000, 15) <= 1


def test_prefix_cache_and_routing():
    c = LRUPrefixCache(2)
    assert [c.lookup(k) for k in (1, 2, 1, 3, 1, 2)] == [False, False, True, False, True, False]
    pre = make_prefix_requests(2000, 100, seed=2)
    rr, aff, bnd = (route(pre, 4, 10, p) for p in ("round_robin", "affinity", "bounded"))
    assert rr["imbalance"] == 1.0 and aff["hit_rate"] > rr["hit_rate"]
    assert bnd["imbalance"] < aff["imbalance"] and bnd["hit_rate"] > rr["hit_rate"]
    assert route([7] * 100, 4, 1, "affinity")["hit_rate"] == 0.99


def test_tensor_parallel_and_cost():
    one = tensor_parallel_plan(70, 1, 80, 80, 8192, 32, 900)
    assert not one["fits"] and one["comm_ms"] == 0
    four = tensor_parallel_plan(70, 4, 80, 80, 8192, 32, 900)
    expected = 1000 * 80 * 2 * (2 * 3 / 4 * 32 * 8192 * 2) / 900e9
    assert four["weights_gb"] == 35.0 and four["comm_ms"] == round(expected, 3)
    assert tensor_parallel_plan(70, 4, 80, 80, 8192, 32, 64)["comm_ms"] > four["comm_ms"]
    assert cost_per_million_tokens(3.6, 2, 1000) == pytest.approx(2.0)


def test_largest_batch_under_tpot():
    b1 = largest_batch_under_tpot(8, 1000, KV8B, 3350, 990, 10.0)
    b4 = largest_batch_under_tpot(8, 4000, KV8B, 3350, 990, 10.0)
    assert b4 < b1
    for b, ctx in ((b1, 1000), (b4, 4000)):
        assert step_time_ms(8, b, b * ctx, KV8B, **H100)[0] <= 10.0 < step_time_ms(8, b + 1, (b + 1) * ctx, KV8B, **H100)[0]


def test_load_sweep_and_capacity():
    from llm_fleet import capacity_under_slo, load_sweep
    step = lambda new, kv_tokens: 5.0 + 0.01 * new
    rows = load_sweep([5, 20, 200], n=200, max_batch=32, step=step, slo_ttft=1000, slo_tpot=50, mean_prompt=200,
                      mean_output=50)
    assert [r["rate"] for r in rows] == [5, 20, 200]
    assert rows[0]["goodput"] >= rows[-1]["goodput"]
    assert rows[-1]["ttft_p99"] > rows[0]["ttft_p99"]
    assert capacity_under_slo([{"rate": 1, "goodput": 1.0}, {"rate": 2, "goodput": 0.5}, {"rate": 3, "goodput": 1.0}]) == 1
    assert capacity_under_slo([{"rate": 1, "goodput": 0.2}]) is None


def test_closed_loop_hides_a_stall():
    from llm_fleet import stall_latencies
    kw = dict(rate_per_s=50, duration_s=20, service_ms=10, stall_at_s=10, stall_s=2)
    open_lat, closed_lat = stall_latencies(closed_loop=False, **kw), stall_latencies(closed_loop=True, **kw)
    assert np.percentile(open_lat, 99) > 1000
    assert np.percentile(closed_lat, 99) == pytest.approx(10)
    assert open_lat.max() == pytest.approx(closed_lat.max(), abs=20)
    assert (open_lat > 100).sum() > 50 and (closed_lat > 100).sum() == 1

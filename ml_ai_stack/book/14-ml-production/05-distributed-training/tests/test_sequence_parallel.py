import pytest
import torch

from sequence_parallel import (attention_reference, merge, partial_attention, ring_attention, simulate_replicas,
                               tensor_parallel_latency)


@pytest.mark.parametrize("devices", [2, 3, 4])
@pytest.mark.parametrize("causal", [False, True])
def test_ring_attention_equals_full_attention(devices, causal):
    torch.manual_seed(devices)
    q, k, v = (torch.randn(2, 3, 12 * devices, 8, dtype=torch.float64) * 3 for _ in range(3))
    out, stats = ring_attention(q, k, v, devices, causal)
    assert torch.allclose(out, attention_reference(q, k, v, causal), atol=1e-12)
    assert stats["largest_score_piece"] * devices ** 2 == stats["full_scores"]
    assert stats["kv_chunks_sent_per_device"] == devices - 1


def test_causal_ring_skips_future_chunks_but_not_communication():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 1, 32, 4, dtype=torch.float64) for _ in range(3))
    _, st = ring_attention(q, k, v, 4, causal=True)
    assert st["chunk_pairs_computed"] == 10 and st["chunk_pairs_total"] == 16        # lower triangle of a 4x4 grid
    _, st2 = ring_attention(q, k, v, 4, causal=False)
    assert st2["chunk_pairs_computed"] == 16


def test_merge_is_exact_for_any_split_of_the_keys_and_is_order_free():
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 6, 8, dtype=torch.float64) * 5 for _ in range(3))
    a = partial_attention(q, k[:, :3], v[:, :3], 0, 0, False)
    b = partial_attention(q, k[:, 3:], v[:, 3:], 0, 3, False)
    m1, l1, o1 = merge(a, b)
    m2, l2, o2 = merge(b, a)
    ref = attention_reference(q, k, v, False)
    assert torch.allclose(o1 / l1, ref) and torch.allclose(o2 / l2, ref)


def test_large_scores_do_not_overflow_thanks_to_the_running_maximum():
    q = torch.full((1, 4, 2), 30.0, dtype=torch.float64)
    k = torch.full((1, 4, 2), 30.0, dtype=torch.float64)
    v = torch.arange(8, dtype=torch.float64).reshape(1, 4, 2)
    out, _ = ring_attention(q, k, v, 2)
    assert torch.isfinite(out).all() and torch.allclose(out, attention_reference(q, k, v, False))


def test_replicas_scale_capacity_but_not_the_latency_floor():
    r1 = simulate_replicas(1, 0.6 / 0.5, 0.5, n_requests=8000)
    r8 = simulate_replicas(8, 0.6 * 8 / 0.5, 0.5, n_requests=8000)
    assert r8["capacity"] == 8 * r1["capacity"] and r8["throughput"] > 6 * r1["throughput"]
    assert r8["p50"] < r1["p50"] and r8["p50"] > 0.3                      # queueing shrinks, the service time itself does not


def test_tensor_parallel_latency_has_a_best_degree():
    lat = [tensor_parallel_latency(0.5, t) for t in (1, 2, 4, 8, 16)]
    assert lat[1] < lat[0] and min(lat) < lat[-1] and lat.index(min(lat)) in (2, 3)

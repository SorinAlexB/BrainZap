import pytest

from allreduce_sim import allreduce_time
from sharding_mem import GB
from dist_practice import (accumulation_comm_share, activation_gb_per_layer, amdahl_serial_fraction,
                           cluster_mtbf_hours, context_parallel_bytes, ddp_step_time, optimal_checkpoint_interval,
                           scaling_efficiency, sharding_strategy, useful_fraction)

SIZES, TIMES = [700e6 / 192] * 192, [0.2 / 192] * 192


def test_bucket_curve_is_u_shaped():
    t = {mb: ddp_step_time(SIZES, TIMES, mb * 1e6, 12.5, 50e-6, 64) for mb in (1, 100, 700)}
    assert t[100] < t[1] and t[100] < t[700]
    # one bucket: no overlap, so backward plus one all-reduce
    assert t[700] == pytest.approx(0.2 + allreduce_time(700e6, 64, 12.5e9, 50e-6))
    # never faster than the backward pass alone
    assert min(t.values()) >= 0.2


def test_no_sync_cuts_communication():
    assert accumulation_comm_share(0.2, 0.5, 1, False) == accumulation_comm_share(0.2, 0.5, 1, True)
    assert accumulation_comm_share(0.2, 0.5, 8, True) < accumulation_comm_share(0.2, 0.5, 8, False)


def test_sharding_strategies_trade_memory_for_traffic():
    r = {k: sharding_strategy(7e9, 8, 8, 450, 50, k) for k in ("ddp", "full", "hybrid")}
    assert r["full"]["state_gb"] < r["hybrid"]["state_gb"] < r["ddp"]["state_gb"]
    assert r["ddp"]["comm_s"] < r["hybrid"]["comm_s"] < r["full"]["comm_s"]
    assert r["hybrid"]["state_gb"] == pytest.approx(16 * 7e9 / 8 / GB)
    with pytest.raises(ValueError):
        sharding_strategy(1e9, 1, 8, 450, 50, "zero4")


def test_sequence_parallel_splits_all_activations():
    a = activation_gb_per_layer(4096, 1, 4096, 1, False)
    assert activation_gb_per_layer(4096, 1, 4096, 1, True) == pytest.approx(a)     # tp=1: nothing to split
    assert activation_gb_per_layer(4096, 1, 4096, 8, True) == pytest.approx(a / 8)
    assert activation_gb_per_layer(4096, 1, 4096, 8, False) > a / 8


def test_context_parallel_traffic_trends():
    u = [context_parallel_bytes(131072, 1, 8192, 1024, P, "ulysses") for P in (2, 8, 32)]
    r = [context_parallel_bytes(131072, 1, 8192, 1024, P, "ring") for P in (2, 8, 32)]
    assert u == sorted(u, reverse=True)                      # Ulysses shrinks with more GPUs
    assert r == sorted(r) and r[-1] < 131072 * 1024 * 2 * 2   # ring grows towards the full K and V
    with pytest.raises(ValueError):
        context_parallel_bytes(1024, 1, 64, 64, 2, "tree")


def test_checkpoint_interval_is_optimal():
    M = cluster_mtbf_hours(48_000, 16_384) * 3600
    tau = optimal_checkpoint_interval(300, M)
    best = useful_fraction(tau, 300, M, 600)
    assert best > useful_fraction(tau / 3, 300, M, 600)
    assert best > useful_fraction(tau * 3, 300, M, 600)
    assert useful_fraction(10 * M, 300, M, 600) == 0.0       # clipped at zero


def test_scaling_and_amdahl():
    eff = scaling_efficiency({8: 100.0, 16: 200.0, 32: 320.0})
    assert eff == {8: 1.0, 16: 1.0, 32: 0.8}
    assert amdahl_serial_fraction(16, 16.0) == pytest.approx(0.0)
    s = 0.01
    assert amdahl_serial_fraction(64, 1 / (s + (1 - s) / 64)) == pytest.approx(s)

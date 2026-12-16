import numpy as np
import pytest

from allreduce_sim import allreduce_time
from distributed_solutions import (checkpoint_plan, microbatches_for_bubble, min_gpus_zero3, naive_root_bytes,
                                   ring_all_gather, ring_bytes_per_worker, scaling_efficiency)
from parallel_sched import bubble_fraction


def test_ring_vs_naive_bytes():
    assert ring_bytes_per_worker(100, 2) == 100
    assert ring_bytes_per_worker(100, 1000) == pytest.approx(199.8)
    assert naive_root_bytes(100, 8) == 1400


def test_min_gpus_zero3():
    assert min_gpus_zero3(7e9, 80) == 2                      # 112 GB / 80
    assert min_gpus_zero3(70e9, 80, other_gb=20) == 19       # 1120 / 60 = 18.67
    assert min_gpus_zero3(1e9, 80) == 1
    assert min_gpus_zero3(1e9, 10, other_gb=10) is None


@pytest.mark.parametrize("p,target", [(4, 0.1), (8, 0.05), (2, 0.5)])
def test_microbatches_for_bubble(p, target):
    m = microbatches_for_bubble(p, target)
    assert bubble_fraction(p, m) <= target
    assert m == 1 or bubble_fraction(p, m - 1) > target
    with pytest.raises(ValueError):
        microbatches_for_bubble(4, 0.0)


@pytest.mark.parametrize("P", [1, 2, 5])
def test_ring_all_gather(P):
    shards = [np.full(6, float(p)) for p in range(P)]
    out, sent = ring_all_gather(shards)
    full = np.concatenate(shards)
    assert all(np.array_equal(o, full) for o in out)
    assert sent == (P - 1) * 6


def test_scaling_efficiency():
    assert scaling_efficiency(1.0, 1e9, 1, 1e9) == 1.0
    e0 = scaling_efficiency(1.0, 1e9, 8, 1e9)
    e1 = scaling_efficiency(1.0, 1e9, 8, 1e9, overlap=0.8)
    assert e0 == pytest.approx(1 / (1 + allreduce_time(1e9, 8, 1e9)))
    assert e1 > e0
    assert scaling_efficiency(1.0, 1e9, 8, 1e9, overlap=1.0) == 1.0


def test_checkpoint_plan():
    assert checkpoint_plan(48, 12) == (24, 48)
    k, peak = checkpoint_plan(100, 1)
    assert k == 10 and peak == 20
    assert checkpoint_plan(48, 12)[1] < 48 * 12


def test_cluster_efficiency():
    from distributed_solutions import cluster_efficiency
    e0 = cluster_efficiency(0.5, 14e9, 8, 8, 450, 50)
    e8 = cluster_efficiency(0.5, 14e9, 8, 8, 450, 50, overlap=0.8)
    assert e0 == pytest.approx(0.812, abs=1e-3)
    assert e8 == pytest.approx(0.956, abs=1e-3)
    assert e0 > scaling_efficiency(0.5, 14e9, 64, 12.5e9)

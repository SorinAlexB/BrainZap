import numpy as np
import pytest
import torch

from allreduce_sim import (allreduce_time, data_parallel_grad, flat_grad, naive_allreduce_time,
                           ring_allreduce, sgd_apply, shard)


def make_model(bn=False):
    torch.manual_seed(0)
    layers = [torch.nn.Linear(10, 16)] + ([torch.nn.BatchNorm1d(16)] if bn else []) + \
             [torch.nn.Tanh(), torch.nn.Linear(16, 1)]
    return torch.nn.Sequential(*layers)


def data(n=64):
    g = torch.Generator().manual_seed(1)
    return torch.randn(n, 10, generator=g), torch.randn(n, 1, generator=g)


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_data_parallel_gradient_equals_large_batch(k):
    m, (X, y) = make_model(), data()
    assert torch.allclose(data_parallel_grad(m, X, y, k), flat_grad(m, X, y), atol=1e-6)


def test_uneven_shards_need_weighting():
    m, (X, y) = make_model(), data(61)
    g = flat_grad(m, X, y)
    assert torch.allclose(data_parallel_grad(m, X, y, 4), g, atol=1e-6)
    assert not torch.allclose(data_parallel_grad(m, X, y, 4, weighted=False), g, atol=1e-4)


def test_batchnorm_breaks_equivalence():
    m, (X, y) = make_model(bn=True), data()
    g, gd = flat_grad(m, X, y), data_parallel_grad(m, X, y, 4)
    assert (gd - g).norm() / g.norm() > 0.05


def test_training_trajectories_match():
    X, y = data()
    a, b = make_model(), make_model()
    for _ in range(30):
        sgd_apply(a, flat_grad(a, X, y), 0.1)
        sgd_apply(b, data_parallel_grad(b, X, y, 4), 0.1)
    wa = torch.cat([p.detach().reshape(-1) for p in a.parameters()])
    wb = torch.cat([p.detach().reshape(-1) for p in b.parameters()])
    assert (wa - wb).abs().max() < 1e-5


def test_shard_sizes():
    X, y = data(10)
    assert [len(s[0]) for s in shard(X, y, 3)] == [4, 3, 3]


@pytest.mark.parametrize("P", [1, 2, 3, 4, 8])
def test_ring_allreduce_equals_sum_and_volume(P):
    rng = np.random.default_rng(P)
    vs = [rng.normal(size=96) for _ in range(P)]      # 96 divisible by every P tried
    out, st = ring_allreduce(vs)
    total = np.sum(vs, axis=0)
    assert all(np.allclose(o, total) for o in out)
    assert st["max_sent_per_worker"] == st["min_sent_per_worker"] == pytest.approx(st["formula"])
    assert st["steps"] == 2 * (P - 1)


def test_ring_allreduce_uneven_length():
    vs = [np.arange(10.0) * (p + 1) for p in range(3)]
    out, _ = ring_allreduce(vs)
    assert all(np.allclose(o, np.arange(10.0) * 6) for o in out)


def test_time_models():
    assert allreduce_time(1e9, 1, 1e9) == 0.0
    assert allreduce_time(1e9, 2, 1e9) == pytest.approx(1.0)
    assert allreduce_time(1e9, 8, 1e9, latency=1e-5) == pytest.approx(2 * 7 / 8 + 14e-5)
    # the ring beats the root-bottleneck scheme by a factor of P / 1 for the bandwidth term
    assert naive_allreduce_time(1e9, 8, 1e9) / allreduce_time(1e9, 8, 1e9) == pytest.approx(8.0)

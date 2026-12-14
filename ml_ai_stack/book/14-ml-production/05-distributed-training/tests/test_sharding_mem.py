import numpy as np
import pytest
import torch

from sharding_mem import (GB, ShardedAdam, adam_update, comm_volume_per_step, model_state_bytes_per_param,
                          per_gpu_state_gb)


def test_zero_paper_example():
    # Psi = 7.5B parameters, 64 ranks, K = 12: 120, 31.4, 16.6 and 1.9 GB
    gb = [7.5e9 * model_state_bytes_per_param(s, 64) / GB for s in range(4)]
    assert gb == pytest.approx([120.0, 31.40625, 16.640625, 1.875])


def test_stage_formulas_and_limits():
    assert model_state_bytes_per_param(0, 1) == 16
    for s in (1, 2, 3):
        assert model_state_bytes_per_param(s, 1) == 16            # one rank: nothing to shard
    assert model_state_bytes_per_param(1, 10 ** 9) == pytest.approx(4)
    assert model_state_bytes_per_param(2, 10 ** 9) == pytest.approx(2)
    assert model_state_bytes_per_param(3, 10 ** 9) == pytest.approx(0, abs=1e-6)
    with pytest.raises(ValueError):
        model_state_bytes_per_param(4, 8)


def test_per_gpu_with_tp_pp():
    assert per_gpu_state_gb(70e9, 0, 1, tp=8, pp=2) == pytest.approx(70e9 * 16 / 16 / GB)
    assert per_gpu_state_gb(70e9, 3, 8, tp=1, pp=1) == pytest.approx(70e9 * 2 / GB)


def test_comm_volume():
    assert comm_volume_per_step(1e9, 0) == comm_volume_per_step(1e9, 2) == 4e9
    assert comm_volume_per_step(1e9, 3) == 6e9


def test_sharded_adam_matches_unsharded_and_torch():
    rng = np.random.default_rng(0)
    n, ranks = 103, 4
    p0 = rng.normal(size=n)
    sh = ShardedAdam(n, ranks, lr=1e-2)
    p_sh, p_ref = p0.copy(), p0.copy()
    m, v = np.zeros(n), np.zeros(n)
    tp = torch.nn.Parameter(torch.tensor(p0))
    opt = torch.optim.Adam([tp], lr=1e-2)
    for t in range(1, 6):
        grads = [rng.normal(size=n) for _ in range(ranks)]
        p_sh = sh.step(p_sh, grads)
        adam_update(p_ref, np.mean(grads, axis=0), m, v, t, lr=1e-2)
        tp.grad = torch.tensor(np.mean(grads, axis=0))
        opt.step()
    assert np.array_equal(p_sh, p_ref)                          # same arithmetic, elementwise
    assert np.allclose(p_sh, tp.detach().numpy(), atol=1e-12)
    assert sum(sh.state_elements_per_rank()) == 2 * n
    assert max(sh.state_elements_per_rank()) <= 2 * (n // ranks + 1)

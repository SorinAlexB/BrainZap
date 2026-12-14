import pytest

from gpu_solutions import (coalescing_efficiency, loss_scale_window, min_batch_for_compute_bound,
                           saxpy_intensity, tile_for_shared_memory)
from gpumodel import A100_BF16, Device, matmul_op, blocked_matmul
import numpy as np


def test_saxpy_intensity():
    assert saxpy_intensity("fp32") == pytest.approx(1 / 6)
    assert saxpy_intensity("fp16") == pytest.approx(1 / 3)


def test_min_batch_is_the_threshold():
    m = min_batch_for_compute_bound(A100_BF16, 4096, 4096, "fp16")
    assert matmul_op(m, 4096, 4096).intensity >= A100_BF16.ridge
    assert matmul_op(m - 1, 4096, 4096).intensity < A100_BF16.ridge
    assert 200 < m < 300
    assert min_batch_for_compute_bound(Device("tiny", 1.0, 1e9), 8, 8) == 1


def test_never_compute_bound_raises():
    with pytest.raises(ValueError):
        min_batch_for_compute_bound(A100_BF16, 4, 4)       # intensity saturates at ~2


def test_coalescing_efficiency():
    assert coalescing_efficiency(1) == 1.0
    assert coalescing_efficiency(2) == 0.5
    assert coalescing_efficiency(32) == pytest.approx(4 / 32)


def test_tile_for_shared_memory_and_traffic():
    t = tile_for_shared_memory(48 * 1024, "fp32")
    assert 2 * t * t * 4 <= 48 * 1024 < 2 * (2 * t) ** 2 * 4
    assert t == 64                                  # 2*64*64*4 = 32 KB fits, 128 would need 128 KB
    A = np.random.default_rng(0).normal(size=(8, 8))
    _, loads = blocked_matmul(A, A, 4)
    assert loads == 2 * 8 ** 3 // 4
    with pytest.raises(ValueError):
        tile_for_shared_memory(4, "fp32")


def test_loss_scale_window():
    lo, hi = loss_scale_window(1e-7, 1.0)
    assert 1e-7 * 2.0 ** lo >= 2.0 ** -24 and 1e-7 * 2.0 ** (lo - 1) < 2.0 ** -24
    assert 2.0 ** hi <= 65504 < 2.0 ** (hi + 1)
    assert loss_scale_window(1e-12, 1e3) is None

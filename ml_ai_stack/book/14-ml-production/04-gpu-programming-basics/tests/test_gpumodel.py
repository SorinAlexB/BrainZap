import numpy as np
import pytest

from gpumodel import (A100_BF16, Device, attention_scores_op, blocked_matmul, decode_tokens_per_second,
                      elementwise_op, emulate_launch, fusion_traffic, grid_stride_kernel, launch_config,
                      matmul_op, naive_matmul_loads, sectors_touched, vector_add_kernel,
                      warp_addresses, warps_per_block)


def test_roofline_basics():
    d = Device("toy", peak_flops=100.0, bandwidth=10.0)
    assert d.ridge == 10.0
    assert d.attainable(2.0) == 20.0 and d.attainable(50.0) == 100.0
    assert d.bound(2.0) == "memory" and d.bound(10.0) == "compute"
    assert d.time_lower_bound(flops=100, bytes_moved=5) == 1.0       # compute limited
    assert d.time_lower_bound(flops=10, bytes_moved=50) == 5.0       # memory limited


def test_a100_ridge_close_to_200():
    assert A100_BF16.ridge == pytest.approx(312e12 / 1.555e12)
    assert 200 < A100_BF16.ridge < 201


def test_matmul_intensity_formula():
    op = matmul_op(4, 4, 4, "fp32")
    assert op.flops == 2 * 4 ** 3 and op.bytes == 4 * 3 * 16
    # square n: intensity = 2n^3 / (3 n^2 b) = 2n / (3b)
    n = 1024
    assert matmul_op(n, n, n, "fp16").intensity == pytest.approx(2 * n / (3 * 2))
    # one row (a matrix-vector product) is about 1 FLOP/byte in fp16
    assert matmul_op(1, 4096, 4096, "fp16").intensity == pytest.approx(1.0, rel=1e-3)


def test_elementwise_and_attention_ops():
    op = elementwise_op(1000, 2, n_inputs=2, dtype="fp32")
    assert op.bytes == 4 * 1000 * 3 and op.flops == 2000
    att = attention_scores_op(4096, 64, "fp16")
    assert att.bytes == 2 * (2 * 4096 * 64 + 4096 ** 2)
    assert A100_BF16.bound(att.intensity) == "memory"


def test_decode_bound_scales_with_dtype():
    t16 = decode_tokens_per_second(A100_BF16, 7e9, "fp16")
    t8 = decode_tokens_per_second(A100_BF16, 7e9, "int8")
    assert t8 == pytest.approx(2 * t16)
    assert t16 == pytest.approx(1.555e12 / 14e9)


def test_fusion_traffic_ratio_is_number_of_stages():
    unfused, fused = fusion_traffic(1000, 5)
    assert unfused == 5 * fused and fused == 2 * 1000 * 2


def test_launch_geometry():
    assert launch_config(1000, 256) == 4 and launch_config(1024, 256) == 4 and launch_config(1025, 256) == 5
    assert warps_per_block(256) == 8 and warps_per_block(33) == 2 and warps_per_block(1) == 1


def test_emulated_vector_add_matches_numpy():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=1000), rng.normal(size=1000)
    out = np.zeros(1000)
    emulate_launch(vector_add_kernel, launch_config(1000, 256), 256, x, y, out)
    np.testing.assert_allclose(out, x + y)


def test_grid_stride_covers_every_element_with_small_grid():
    x = np.arange(100.0)
    out = np.zeros(100)
    emulate_launch(grid_stride_kernel, 2, 8, x, out)     # only 16 threads for 100 elements
    np.testing.assert_allclose(out, 2 * x)


def test_coalescing_sector_counts():
    assert sectors_touched(warp_addresses(1)) == 4        # 32 * 4 B = 128 B = 4 sectors
    assert sectors_touched(warp_addresses(2)) == 8
    assert sectors_touched(warp_addresses(8)) == 32       # each thread in its own sector
    assert sectors_touched(warp_addresses(32)) == 32      # never more than one per thread
    assert sectors_touched([0] * 32) == 1                 # broadcast


@pytest.mark.parametrize("tile", [1, 2, 4, 8])
def test_blocked_matmul_correct_and_traffic_formula(tile):
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(16, 16)), rng.normal(size=(16, 16))
    C, loads = blocked_matmul(A, B, tile)
    np.testing.assert_allclose(C, A @ B, atol=1e-10)
    assert loads == naive_matmul_loads(16) // tile

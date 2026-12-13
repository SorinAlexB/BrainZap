import numpy as np
import pytest

from gpu_solutions import array_utilisation
from systolic import systolic_matmul, tiled_cycles


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
def test_matches_matmul_and_cycle_count(n):
    rng = np.random.default_rng(n)
    A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    C, cycles, macs, busy = systolic_matmul(A, B)
    assert np.allclose(C, A @ B)
    assert cycles == 3 * n - 2 and macs == n ** 3 and sum(busy) == macs and len(busy) == cycles


def test_busy_cells_by_hand_for_n_2():
    _, _, _, busy = systolic_matmul(np.eye(2), np.ones((2, 2)))
    assert busy == [1, 3, 3, 1]


def test_identity_and_zero():
    A = np.arange(9.0).reshape(3, 3)
    assert np.allclose(systolic_matmul(A, np.eye(3))[0], A)
    assert np.allclose(systolic_matmul(A, np.zeros((3, 3)))[0], 0)


def test_tiled_cycles_and_utilisation():
    assert tiled_cycles(64, 64, 64, 8) == 64 * 8 * 22
    for n in (2, 4, 8):
        _, cycles, macs, busy = systolic_matmul(np.ones((n, n)), np.ones((n, n)))
        assert array_utilisation(n) == pytest.approx(macs / (n * n * cycles))
    assert array_utilisation(1000) == pytest.approx(1 / 3, abs=1e-3)


def test_rejects_non_square():
    with pytest.raises(AssertionError):
        systolic_matmul(np.ones((2, 3)), np.ones((3, 2)))

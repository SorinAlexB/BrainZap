import numpy as np
import pytest
from scipy.spatial.distance import cdist

from hardware_demo import (amdahl_speedup, count_primes, fake_download, from_binary,
                           python_dot, python_sum, to_binary, wrap_int)
from hardware_solutions import (chunked_mean_var, combine_mean_var, chunk_stats,
                                pairwise_sq_dists, pairwise_sq_dists_loop,
                                parallel_fraction, wrap_uint)


def test_twos_complement_round_trip():
    for bits in (4, 8, 16):
        for n in range(-(2 ** (bits - 1)), 2 ** (bits - 1)):
            s = to_binary(n, bits)
            assert len(s) == bits and from_binary(s) == n
    assert to_binary(-1, 8) == "11111111"
    with pytest.raises(OverflowError):
        to_binary(128, 8)


def test_wrap_matches_numpy():
    for dtype, bits in [(np.int8, 8), (np.int16, 16), (np.int32, 32)]:
        info = np.iinfo(dtype)
        for n in [info.max, info.min]:
            for delta in (1, -1, 7):
                expected = (np.array([n], dtype=dtype) + np.array([delta], dtype=dtype))[0]
                assert wrap_int(n + delta, bits) == int(expected)
    assert wrap_uint(300, 8) == 44 == int((np.array([200], np.uint8) + np.uint8(100))[0])


def test_amdahl():
    assert amdahl_speedup(1.0, 8) == pytest.approx(8)
    assert amdahl_speedup(0.0, 8) == pytest.approx(1)
    assert amdahl_speedup(0.9, 10**9) == pytest.approx(10, rel=1e-6)
    with pytest.raises(ValueError):
        amdahl_speedup(1.5, 2)


def test_parallel_fraction_inverts_amdahl():
    for p in (0.1, 0.5, 0.9, 0.99):
        for n in (2, 4, 64):
            assert parallel_fraction(amdahl_speedup(p, n), n) == pytest.approx(p)
    assert parallel_fraction(3.2, 4) == pytest.approx(0.6875 / 0.75)


def test_count_primes_known_values():
    assert count_primes((0, 100)) == 25
    assert count_primes((0, 10_000)) == 1229          # primes below 10,000
    assert count_primes((0, 10)) + count_primes((10, 100)) == 25


def test_python_loops_match_numpy():
    rng = np.random.default_rng(0)
    x, y = rng.random(1000), rng.random(1000)
    assert python_sum(x.tolist()) == pytest.approx(x.sum(), rel=1e-12)
    assert python_dot(x.tolist(), y.tolist()) == pytest.approx(x @ y, rel=1e-12)
    assert fake_download(0.0) == 0.0


def test_pairwise_sq_dists():
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(20, 5)), rng.normal(size=(15, 5))
    ours = pairwise_sq_dists(X, Y)
    assert ours.shape == (20, 15)
    np.testing.assert_allclose(ours, cdist(X, Y, "sqeuclidean"), atol=1e-10)
    np.testing.assert_allclose(ours, pairwise_sq_dists_loop(X, Y), atol=1e-10)
    same = pairwise_sq_dists(X, X)
    assert (same >= 0).all() and np.allclose(np.diag(same), 0, atol=1e-10)


def test_chunked_mean_var():
    rng = np.random.default_rng(2)
    data = rng.normal(loc=1e6, scale=3.0, size=10_000)       # large mean: a stability test
    chunks = np.array_split(data, [7, 100, 2500, 2500, 9000])  # includes an empty chunk
    mean, var = chunked_mean_var(chunks)
    assert mean == pytest.approx(data.mean(), rel=1e-12)
    assert var == pytest.approx(data.var(), rel=1e-9)
    a, b = chunk_stats(data[:10]), chunk_stats(data[10:])
    n, m, m2 = combine_mean_var(a, b)
    assert n == 10_000 and m2 / n == pytest.approx(data.var(), rel=1e-9)
    with pytest.raises(ValueError):
        chunked_mean_var([])

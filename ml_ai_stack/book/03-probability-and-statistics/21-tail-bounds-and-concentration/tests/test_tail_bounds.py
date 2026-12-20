import numpy as np
import pytest
from scipy import stats

from tail_bounds import (bernstein_bound, best_of_k_gap, binomial_log_mgf, chebyshev_bound, chernoff_bound,
                         deviation_rate, hoeffding_bound, hoeffding_radius, jensen_gap, markov_bound, sample_size)


def test_markov_chebyshev_hold():
    x = np.random.default_rng(0).exponential(1, 200000)
    for a in [1.5, 3, 6]:
        assert np.mean(x >= a) <= markov_bound(1, a)
        assert np.mean(np.abs(x - 1) >= a) <= chebyshev_bound(1, a)
    with pytest.raises(ValueError):
        markov_bound(1, 0)


def test_chernoff_beats_chebyshev_and_holds():
    for a in [65, 75]:
        b, t = chernoff_bound(binomial_log_mgf(100, 0.5), a)
        assert stats.binom.sf(a - 1, 100, 0.5) <= b < chebyshev_bound(25, a - 50) and t > 0


def test_hoeffding_bernstein_hold():
    for n, eps in [(100, 0.05), (200, 0.08)]:
        sim = deviation_rate(0.9, n, eps, 20000)
        assert sim <= bernstein_bound(n, eps, 0.09, 0.9) <= hoeffding_bound(n, eps)


def test_union_and_selection():
    assert hoeffding_radius(500, 0.05, 100) > hoeffding_radius(500, 0.05, 1)
    opt, fail = best_of_k_gap(50, 500, trials=500)
    assert opt > 0.02 and fail <= 0.05


def test_sample_sizes_and_jensen():
    h, c, z = (sample_size(0.02, 0.05, m) for m in ["hoeffding", "chebyshev", "normal"])
    assert z < h < c
    assert sample_size(0.02, 0.05, k=10) > h
    x = np.random.default_rng(1).exponential(1, 100000)
    assert jensen_gap(np.log, x) < 0 < jensen_gap(np.exp, x / 10)

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from tail_bounds_solutions import (cantelli_bound, chernoff_poisson, dkw_radius, median_of_means, sup_cdf_deviation,
                                   ucb_bonus)
from tail_bounds import chebyshev_bound, hoeffding_radius


def test_cantelli_and_poisson():
    assert cantelli_bound(1, 2) < chebyshev_bound(1, 2)
    for a in [15, 20]:
        assert stats.poisson.sf(a - 1, 10) <= chernoff_poisson(10, a) < 1


def test_dkw():
    r = dkw_radius(200, 0.05)
    assert np.mean(sup_cdf_deviation(200, 2000) > r) <= 0.05


def test_median_of_means_is_robust():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 990), np.full(10, 1000.0)])
    assert abs(median_of_means(x, 30)) < 0.5 < abs(x.mean())


def test_ucb_bonus():
    assert ucb_bonus(10, 100) == pytest.approx(np.sqrt(2 * np.log(100) / 10))
    assert ucb_bonus(100, 100) < ucb_bonus(10, 100)

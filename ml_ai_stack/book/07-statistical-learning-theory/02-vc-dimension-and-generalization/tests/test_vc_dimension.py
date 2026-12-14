import itertools
import math

import numpy as np
import pytest

from vc_dimension import (growth_formula, halfplane_realizable, interval_realizable,
                          is_shattered, realizable_labelings, sauer_bound,
                          sup_gap_thresholds, threshold_realizable, vc_generalization_bound)
from vc_solutions import (rectangle_realizable, sauer_fraction_of_2m, sauer_ratio, sin_labels, sin_theta_for,
                          two_intervals_realizable, vc_sample_size)


def test_vc_dimensions_by_brute_force():
    rng = np.random.default_rng(0)
    assert is_shattered(np.array([0.4]), "threshold")
    assert is_shattered(rng.random(2), "interval")
    assert is_shattered(np.array([[0, 0], [1, 0], [0, 1.0]]), "halfplane")
    for _ in range(20):
        assert not is_shattered(rng.random(2), "threshold")
        assert not is_shattered(rng.random(3), "interval")
        assert not is_shattered(rng.normal(size=(4, 2)), "halfplane")


def test_growth_counts_match_formulas_and_sauer():
    rng = np.random.default_rng(1)
    for m in range(1, 8):
        for cls, d in (("threshold", 1), ("interval", 2), ("halfplane", 3)):
            pts = rng.normal(size=(m, 2)) if cls == "halfplane" else rng.random(m)
            n = len(realizable_labelings(pts, cls))
            assert n == growth_formula(m, cls)
            assert n <= sauer_bound(m, d)


def test_halfplane_lp_against_brute_force_lines():
    """Compare the LP with a direct search over many random lines (for separable cases)."""
    rng = np.random.default_rng(2)
    pts = rng.normal(size=(5, 2))
    W = rng.normal(size=(20000, 2))
    B = rng.normal(size=20000) * 2
    found = {tuple(((pts @ w + b) >= 0).astype(int)) for w, b in zip(W, B)}
    lp = set(realizable_labelings(pts, "halfplane"))
    assert found <= lp                 # every labelling a line produces is LP-feasible
    assert len(lp) == growth_formula(5, "halfplane")


def test_collinear_and_xor_cases():
    assert not halfplane_realizable(np.array([[0, 0], [1, 1], [2, 2.0]]), np.array([1, 0, 1]))
    sq = np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]])
    assert not halfplane_realizable(sq, np.array([1, 0, 0, 1]))
    assert halfplane_realizable(sq, np.array([1, 1, 0, 0]))
    assert not threshold_realizable(np.array([0.1, 0.2]), np.array([1, 0]))
    assert not interval_realizable(np.array([0.1, 0.2, 0.3]), np.array([1, 0, 1]))


def test_sup_gap_matches_fine_grid():
    rng = np.random.default_rng(3)
    ts = np.linspace(0, 1, 100001)
    for t_star in (0.4, 0.75):
        x = rng.random(25)
        LD = np.abs(ts - t_star)
        LS = np.mean((x[:, None] >= ts).astype(int) != (x[:, None] >= t_star), axis=0)
        assert sup_gap_thresholds(x, t_star) == pytest.approx((LD - LS).max(), abs=2e-5)


def test_vc_bound_holds_in_simulation():
    rng = np.random.default_rng(4)
    bound = vc_generalization_bound(200, 1, 0.05)
    gaps = np.array([sup_gap_thresholds(rng.random(200), 0.3) for _ in range(2000)])
    assert np.mean(gaps > bound) <= 0.05
    assert np.quantile(gaps, 0.95) > bound / 10
    with pytest.raises(ValueError):
        vc_generalization_bound(2, 3, 0.05)


def test_rectangles_and_two_intervals():
    diamond = np.array([[1, 0], [-1, 0], [0, 1], [0, -1.0]])
    assert all(rectangle_realizable(diamond, np.array(l)) for l in itertools.product((0, 1), repeat=4))
    rng = np.random.default_rng(5)
    for _ in range(10):
        pts = rng.normal(size=(5, 2))
        assert not all(rectangle_realizable(pts, np.array(l)) for l in itertools.product((0, 1), repeat=5))
    x4, x5 = np.array([0.1, 0.4, 0.6, 0.9]), np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    assert all(two_intervals_realizable(x4, np.array(l)) for l in itertools.product((0, 1), repeat=4))
    assert not two_intervals_realizable(x5, np.array([1, 0, 1, 0, 1]))


def test_vc_sample_size_is_smallest():
    for d, eps in ((3, 0.1), (1, 0.2), (10, 0.15)):
        m = vc_sample_size(d, eps, 0.05)
        assert vc_generalization_bound(m, d, 0.05) <= eps
        assert m == d or vc_generalization_bound(m - 1, d, 0.05) > eps
    assert vc_sample_size(3, 0.1, 0.05) == 7197


def test_sauer_fraction_of_2m():
    assert sauer_fraction_of_2m(20, 10) == pytest.approx(0.59, abs=0.005)
    assert sauer_fraction_of_2m(50, 10) == pytest.approx(1.2e-5, rel=0.05)
    assert sauer_fraction_of_2m(100, 10) == pytest.approx(1.5e-17, rel=0.05)


def test_sauer_ratio_and_sin_class():
    assert max(sauer_ratio(m, d) for m in range(1, 61) for d in range(1, m + 1)) <= 1
    assert sauer_ratio(1, 1) == pytest.approx(2 / math.e)
    x = 10.0 ** -np.arange(1, 6)
    for labels in itertools.product((0, 1), repeat=5):
        assert tuple(sin_labels(sin_theta_for(labels), x)) == labels

import math

import numpy as np
import pytest
import scipy.stats as st
from scipy.spatial.distance import jensenshannon

from drift_monitor import (bin_proportions, first_alert, js_divergence, kl_divergence, kolmogorov_sf,
                           ks_pvalue, ks_statistic, make_concept_world, make_covariate_world,
                           make_world, psi, psi_categorical, psi_from_proportions, psi_label,
                           quantile_edges, windows_with_changepoint)


def test_bins_cover_everything():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=1000)
    edges = quantile_edges(ref, 10)
    p = bin_proportions(ref, edges)
    assert len(p) == 10 and p.sum() == pytest.approx(1.0)
    assert np.allclose(p, 0.1, atol=0.01)
    far = bin_proportions(np.array([100.0, -100.0]), edges)   # outliers land in the end bins
    assert far.sum() == pytest.approx(1.0) and far[0] == 0.5 and far[-1] == 0.5


def test_psi_zero_for_identical_and_symmetric():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=2000), rng.normal(0.5, 1, 2000)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-12)
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.4, 0.3, 0.3])
    assert psi_from_proportions(p, q) == pytest.approx(psi_from_proportions(q, p))
    assert psi_from_proportions(p, q) > 0
    assert psi(a, b) > psi(a, rng.normal(0.1, 1, 2000))


def test_psi_equals_sum_of_both_kls():
    p, q = np.array([0.5, 0.3, 0.2]), np.array([0.4, 0.3, 0.3])
    assert psi_from_proportions(p, q) == pytest.approx(kl_divergence(q, p) + kl_divergence(p, q))


def test_psi_empty_bin_is_finite():
    v = psi_from_proportions(np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.5, 0.5]))
    assert math.isfinite(v) and v > 1


def test_psi_noise_floor():
    rng = np.random.default_rng(2)
    n = 1000
    vals = [psi(rng.normal(size=n), rng.normal(size=n)) for _ in range(200)]
    assert np.mean(vals) == pytest.approx(9 * 2 / n, rel=0.15)   # (bins - 1)(1/n + 1/m)


def test_psi_categorical_and_label():
    assert psi_categorical(list("aabbc"), list("aabbc")) == pytest.approx(0.0)
    assert psi_categorical(list("aaaa"), list("bbbb")) > 1
    assert [psi_label(0.05), psi_label(0.15), psi_label(0.4)] == ["stable", "moderate", "large"]


def test_ks_statistic_matches_scipy():
    rng = np.random.default_rng(3)
    for shift in (0.0, 0.3, 1.0):
        a, b = rng.normal(size=700), rng.normal(shift, 1, 500)
        assert ks_statistic(a, b) == pytest.approx(st.ks_2samp(a, b).statistic, abs=1e-12)


def test_ks_statistic_handles_ties_and_disjoint():
    assert ks_statistic(np.array([1, 1, 2.0]), np.array([1, 1, 2.0])) == 0
    assert ks_statistic(np.array([0.0, 1.0]), np.array([5.0, 6.0])) == 1.0
    assert ks_statistic(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0])) == pytest.approx(0.5)


def test_kolmogorov_sf_matches_scipy():
    for t in (0.3, 0.8, 1.36, 2.0):
        assert kolmogorov_sf(t) == pytest.approx(st.kstwobign.sf(t), abs=1e-9)
    assert kolmogorov_sf(0.0) == 1.0
    assert kolmogorov_sf(1.3581) == pytest.approx(0.05, abs=1e-3)   # the classic 5% critical value


def test_ks_pvalue_close_to_scipy_for_large_samples():
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=3000), rng.normal(0.08, 1, 3000)
    d = ks_statistic(a, b)
    ours = ks_pvalue(d, 3000, 3000)
    ref = st.ks_2samp(a, b, method="asymp").pvalue
    assert ours == pytest.approx(ref, rel=0.1)


def test_ks_p_values_roughly_uniform_without_drift():
    rng = np.random.default_rng(5)
    ps = [ks_pvalue(ks_statistic(rng.normal(size=500), rng.normal(size=500)), 500, 500) for _ in range(400)]
    assert np.mean(np.array(ps) < 0.05) == pytest.approx(0.05, abs=0.03)


def test_kl_and_js_match_scipy():
    p, q = np.array([0.1, 0.4, 0.5]), np.array([0.3, 0.3, 0.4])
    assert kl_divergence(p, q) == pytest.approx(st.entropy(p, q))
    assert js_divergence(p, q) == pytest.approx(jensenshannon(p, q) ** 2)
    assert js_divergence(p, q) == pytest.approx(js_divergence(q, p))
    assert 0 <= js_divergence(p, np.array([0.0, 0.0, 1.0])) <= math.log(2)


def test_kl_properties():
    p, q = np.array([0.5, 0.5]), np.array([0.9, 0.1])
    assert kl_divergence(p, p) == 0
    assert kl_divergence(p, q) != pytest.approx(kl_divergence(q, p))   # not symmetric
    assert kl_divergence(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == math.inf
    assert kl_divergence(np.array([1.0, 0.0]), np.array([0.5, 0.5])) == pytest.approx(math.log(2))


def test_worlds_have_expected_shifts():
    rng = np.random.default_rng(6)
    x0, y0 = make_covariate_world(4000, rng)
    x1, y1 = make_covariate_world(4000, rng, shift=1.0)
    assert psi(x0[:, 0], x1[:, 0]) > 0.5 and psi(x0[:, 1], x1[:, 1]) < 0.05
    xc0, yc0 = make_concept_world(4000, rng)
    xc1, yc1 = make_concept_world(4000, rng, drift=True)
    assert psi(xc0[:, 0], xc1[:, 0]) < 0.05           # inputs unchanged
    assert np.corrcoef(xc0[:, 0], yc0)[0, 1] > 0.3 > -0.3 > np.corrcoef(xc1[:, 0], yc1)[0, 1]
    xl, yl = make_world(4000, rng, prior=0.2)
    assert yl.mean() == pytest.approx(0.2, abs=0.03)


def test_first_alert_and_windows():
    rng = np.random.default_rng(7)
    ref = rng.normal(size=3000)
    w = windows_with_changepoint(12, 6, 1000, rng, shift=1.0)
    assert first_alert(w, ref, ks_statistic, 0.2) == 6
    assert first_alert(w[:6], ref, ks_statistic, 0.2) is None

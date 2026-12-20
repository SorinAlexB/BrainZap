import numpy as np
import pytest

from mgf_transforms import (MGFS, beta_from_gammas, beta_mean_var, box_muller, convolve_densities, empirical_mgf,
                            exponential_race, gamma_pdf, lognormal_density, moments_from_mgf, uniform_order_stats)


def test_moments_from_mgf():
    assert moments_from_mgf(MGFS["normal"]) == pytest.approx([0, 1, 0, 3], abs=1e-2)
    assert moments_from_mgf(lambda t: MGFS["exponential"](t, 2.0), 2) == pytest.approx([0.5, 0.5], abs=1e-2)


def test_empirical_mgf_and_convolution():
    x = np.random.default_rng(0).normal(size=200000)
    assert empirical_mgf(x, 0.5) == pytest.approx(MGFS["normal"](0.5), rel=0.01)
    g = np.linspace(0, 20, 4001)
    c = convolve_densities(lambda v: gamma_pdf(v, 2), lambda v: gamma_pdf(v, 2), g)
    assert np.abs(c - gamma_pdf(g, 4)).max() < 0.005


def test_transformations():
    y = np.linspace(0.01, 30, 30000)
    assert np.trapezoid(lognormal_density(y), y) == pytest.approx(1.0, abs=0.01)
    a, b = box_muller(100000, seed=1)
    assert abs(a.mean()) < 0.02 and a.std() == pytest.approx(1, abs=0.02) and abs(np.corrcoef(a, b)[0, 1]) < 0.02


def test_order_stats_and_race():
    O = uniform_order_stats(4, 50000, seed=2)
    assert O.mean(0) == pytest.approx([0.2, 0.4, 0.6, 0.8], abs=0.01)
    m, w = exponential_race([1, 1], 50000, seed=3)
    assert m.mean() == pytest.approx(0.5, rel=0.03) and (w == 0).mean() == pytest.approx(0.5, abs=0.01)
    r, s = beta_from_gammas(3, 1, 50000)
    assert r.mean() == pytest.approx(beta_mean_var(3, 1)[0], abs=0.01) and abs(np.corrcoef(r, s)[0, 1]) < 0.02

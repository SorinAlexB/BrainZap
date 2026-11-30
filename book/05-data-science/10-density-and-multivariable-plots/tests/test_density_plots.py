import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from density_plots import (binned_kde2d, corr_heatmap, epanechnikov_kernel, facet, grid_peaks,
                           histogram_density, integrate, ise_against_normal, kde, kde_reflect,
                           lint_heatmap, mass_below_zero, n_modes, scott_bandwidth,
                           silverman_bandwidth)
from density_plots_solutions import critical_bandwidth, loo_cv_bandwidth, ordered_violin_widths


def bimodal(seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(-3, 1, 300), rng.normal(3, 1, 300)])


def test_kde_integrates_to_one_for_both_kernels():
    x = bimodal()
    g = np.linspace(-20, 20, 4001)
    for kern in ("gaussian", "epanechnikov"):
        assert abs(integrate(kde(g, x, 0.5, kern), g) - 1) < 1e-3
    u = np.linspace(-1, 1, 2001)
    assert abs(integrate(epanechnikov_kernel(u), u) - 1) < 1e-6


def test_kde_matches_scipy_gaussian_kde_with_equal_bandwidth():
    x = bimodal(1)
    g = np.linspace(-8, 8, 301)
    h = 0.45
    ref = stats.gaussian_kde(x, bw_method=h / x.std(ddof=1)).evaluate(g)
    assert np.allclose(kde(g, x, h), ref, atol=1e-12)


def test_bandwidth_controls_the_number_of_modes():
    x = bimodal(2)
    g = np.linspace(-25, 25, 3001)
    assert n_modes(kde(g, x, 0.5)) == 2
    assert n_modes(kde(g, x, 0.05)) > 2
    assert n_modes(kde(g, x, 8.0)) == 1


def test_rules_of_thumb_scale_with_n():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=1000), rng.normal(size=16_000)
    assert 0.5 < silverman_bandwidth(b) / silverman_bandwidth(a) < 0.6       # 16^(-1/5) = 0.574
    assert silverman_bandwidth(a) < scott_bandwidth(a)
    assert abs(scott_bandwidth(a) - 1.06 * a.std(ddof=1) * 1000 ** -0.2) < 1e-12


def test_reflection_removes_mass_below_zero_and_keeps_total_mass():
    x = np.random.default_rng(0).exponential(1.0, 2000)
    assert mass_below_zero(x, 0.3) > 0.02
    g = np.linspace(0, 12, 3001)
    assert abs(integrate(kde_reflect(g, x, 0.3), g) - 1) < 0.01


def test_histogram_density_integrates_to_one():
    x = np.random.default_rng(0).normal(size=1000)
    g = np.linspace(-6, 6, 12001)
    assert abs(integrate(histogram_density(g, x, 20), g) - 1) < 1e-3


def test_ise_has_a_bias_variance_minimum():
    h_small, h_mid, h_big = (ise_against_normal(h, n=300, reps=20) for h in (0.03, 0.4, 3.0))
    assert h_mid < h_small and h_mid < h_big


def test_hexbin_counts_sum_to_n_and_density_peaks_are_the_centres():
    rng = np.random.default_rng(0)
    big = rng.normal([0, 0], [2.0, 2.0], size=(30_000, 2))
    small = rng.normal([3, 3], [0.25, 0.25], size=(10_000, 2))
    pts = np.vstack([big, small])
    fig, ax = plt.subplots()
    hb = ax.hexbin(pts[:, 0], pts[:, 1], gridsize=40, bins=None)
    assert int(hb.get_array().sum()) == len(pts)
    plt.close(fig)
    dens, xe, ye = binned_kde2d(pts, bins=80, bandwidth_bins=2.0)
    cell = (xe[1] - xe[0]) * (ye[1] - ye[0])
    assert abs(dens.sum() * cell - 1) < 0.02
    peaks = grid_peaks(dens, xe, ye, k=2)
    assert any(np.hypot(px - 3, py - 3) < 0.3 for px, py in peaks)
    assert any(np.hypot(px, py) < 0.8 for px, py in peaks)


def test_violin_matches_kde_with_same_bandwidth():
    x = np.random.default_rng(3).gamma(3.0, 1.0, 400)
    h = 0.35
    fig, ax = plt.subplots()
    parts = ax.violinplot([x], positions=[0], widths=1.0, bw_method=h / x.std(ddof=1), points=120)
    verts = parts["bodies"][0].get_paths()[0].vertices
    ys, half = ordered_violin_widths(verts, 0.0)
    mine = kde(ys, x, h)
    assert np.allclose(half / half.max(), mine / mine.max(), atol=1e-6)
    plt.close(fig)


def test_facet_one_axis_per_level_with_shared_limits():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": np.repeat(list("abcd"), 50), "x": rng.normal(size=200), "y": rng.normal(size=200)})
    fig, axes = facet(df, "g", lambda ax, d: ax.scatter(d["x"], d["y"]), ncols=2)
    assert len(axes) == 4
    assert len({ax.get_xlim() for ax in axes}) == 1 and len({ax.get_ylim() for ax in axes}) == 1
    assert [ax.get_title() for ax in axes] == [f"g = {k}" for k in "abcd"]
    plt.close(fig)


def test_corr_heatmap_has_symmetric_limits_and_diverging_map():
    rng = np.random.default_rng(0)
    corr = np.corrcoef(rng.normal(size=(4, 50)))
    fig, ax = plt.subplots()
    corr_heatmap(ax, corr, list("abcd"))
    assert ax.get_images()[0].get_clim() == (-1.0, 1.0)
    assert ax.get_images()[0].get_cmap().name == "RdBu_r"
    assert lint_heatmap(ax) == []
    fig2, ax2 = plt.subplots()
    ax2.imshow(corr, cmap="viridis")
    assert len(lint_heatmap(ax2)) == 2
    plt.close(fig)
    plt.close(fig2)


def test_loo_cv_bandwidth_is_moderate_and_close_to_silverman():
    x = np.random.default_rng(0).normal(size=400)
    h = loo_cv_bandwidth(x, np.geomspace(0.02, 3.0, 40))
    assert 0.1 < h < 1.0
    assert 0.5 < h / silverman_bandwidth(x) < 2.0


def test_critical_bandwidth_separates_one_and_two_modes():
    x = bimodal(5)
    hc = critical_bandwidth(x)
    g = np.linspace(x.min() - 15, x.max() + 15, 6001)
    assert n_modes(kde(g, x, hc * 1.05), min_height=0.0) == 1
    assert n_modes(kde(g, x, hc * 0.9), min_height=0.0) >= 2
    one = np.random.default_rng(0).normal(size=300)
    assert critical_bandwidth(one) < hc

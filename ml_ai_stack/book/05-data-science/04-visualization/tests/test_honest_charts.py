import math

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from honest_charts import (bank_to_45, drawn_bar_lengths, freedman_diaconis_bins, is_monotone, lie_factor,  # noqa: E402
                           lint_axes, srgb_to_lightness, sturges_bins)
from visualization_solutions import diverging_ok, index_to_100, scott_bins, truncated_lie_factor  # noqa: E402


def test_lie_factor():
    assert lie_factor(50, 52, 50, 52) == pytest.approx(1.0)
    assert lie_factor(50, 52, *drawn_bar_lengths([50, 52], 49)) == pytest.approx(50.0)
    assert lie_factor(1, 2, 1, 4) == pytest.approx(3.0)              # area of a doubled icon


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bin_rules_match_numpy(seed):
    x = np.random.default_rng(seed).standard_t(3, size=700)
    assert freedman_diaconis_bins(x) == len(np.histogram_bin_edges(x, bins="fd")) - 1
    assert sturges_bins(x.size) == len(np.histogram_bin_edges(x, bins="sturges")) - 1
    assert scott_bins(x) == len(np.histogram_bin_edges(x, bins="scott")) - 1


def test_bank_to_45_makes_median_slope_one():
    t = np.linspace(0, 20, 200)
    y = np.sin(t) * 3 + t
    r = bank_to_45(t, y)
    drawn = np.abs(np.diff(y) / np.diff(t)) * r * np.ptp(t) / np.ptp(y)
    assert np.median(drawn) == pytest.approx(1.0)
    assert bank_to_45([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)    # a straight diagonal is already 45 degrees


def test_lightness_known_values():
    assert srgb_to_lightness(np.array([0.0, 0.0, 0.0])) == pytest.approx(0.0)
    assert srgb_to_lightness(np.array([1.0, 1.0, 1.0])) == pytest.approx(100.0)
    assert srgb_to_lightness(np.array([0.5, 0.5, 0.5])) == pytest.approx(53.39, abs=0.01)  # standard mid-gray L*
    assert srgb_to_lightness(np.array([1.0, 0.0, 0.0])) == pytest.approx(53.24, abs=0.01)  # pure red L*


def test_colormap_monotonicity():
    s = np.linspace(0, 1, 11)
    assert is_monotone(srgb_to_lightness(matplotlib.colormaps["viridis"](s)[:, :3]))
    assert not is_monotone(srgb_to_lightness(matplotlib.colormaps["jet"](s)[:, :3]))
    assert is_monotone([3, 2, 2, 1]) and not is_monotone([1, 3, 2])


def test_lint_axes():
    fig, ax = plt.subplots()
    ax.bar(["a", "b"], [10, 11])
    ax.set_ylim(9, 12)
    w = lint_axes(ax)
    assert any("starts at 9" in m for m in w) and any("label" in m for m in w)
    ax.set_ylim(0, 12)
    ax.set_ylabel("value")
    assert lint_axes(ax) == []
    ax.twinx()
    assert any("second y axis" in m for m in lint_axes(ax))
    fig2, ax2 = plt.subplots()
    ax2.imshow(np.eye(3), cmap="jet")
    ax2.set_ylabel("row")
    assert any("rainbow" in m for m in lint_axes(ax2))
    ax2.set_yscale("log")
    assert any("log" in m for m in lint_axes(ax2))
    plt.close("all")


def test_truncated_lie_factor():
    assert truncated_lie_factor(120, 150, 100) == pytest.approx(6.0)
    assert truncated_lie_factor(120, 150, 0) == pytest.approx(1.0)


def test_index_to_100():
    assert index_to_100([2.0, 3.0, 1.0]) == pytest.approx([100, 150, 50])
    with pytest.raises(ValueError):
        index_to_100([0, 1])


def test_scott_fewer_bins_than_fd_on_heavy_tails():
    x = np.random.default_rng(5).standard_cauchy(2000)
    assert scott_bins(x) < freedman_diaconis_bins(x)
    assert math.isclose((24 * math.sqrt(math.pi)) ** (1 / 3), 3.49, abs_tol=0.005)


def test_diverging_ok():
    assert diverging_ok("RdBu") and diverging_ok("coolwarm")
    assert not any(diverging_ok(n) for n in ["PuOr", "seismic", "bwr", "jet"])

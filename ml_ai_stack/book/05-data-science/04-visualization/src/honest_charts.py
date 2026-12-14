"""Chapter 5.4: measuring whether a chart tells the truth.

Small, testable functions: Tufte's lie factor, histogram bin rules, banking to 45
degrees, perceptual lightness of a colormap, and a linter for matplotlib axes.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def lie_factor(data_first: float, data_second: float, drawn_first: float, drawn_second: float) -> float:
    """Tufte's lie factor: relative change shown in the graphic / relative change in the data."""
    data_effect = (data_second - data_first) / data_first
    drawn_effect = (drawn_second - drawn_first) / drawn_first
    return drawn_effect / data_effect


def drawn_bar_lengths(values: Sequence[float], axis_start: float) -> list[float]:
    """Visible length of each bar when the value axis starts at `axis_start` instead of 0."""
    return [v - axis_start for v in values]


def sturges_bins(n: int) -> int:
    """Sturges' rule: ceil(log2 n) + 1 bins."""
    return math.ceil(math.log2(n)) + 1


def freedman_diaconis_bins(x: Sequence[float]) -> int:
    """Number of equal-width bins with Freedman-Diaconis width 2 * IQR * n^(-1/3)."""
    a = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(a, [25, 75])
    width = 2 * (q3 - q1) * a.size ** (-1 / 3)
    if width == 0:
        return 1
    return max(1, math.ceil((a.max() - a.min()) / width))


def bank_to_45(x: Sequence[float], y: Sequence[float]) -> float:
    """Aspect ratio (height / width) that makes the median absolute segment slope 45 degrees.

    On a plot of width W and height H the data ranges Rx, Ry are stretched to fill the
    box, so a segment with data slope s is drawn with slope s * (H / Ry) / (W / Rx).
    Setting the median drawn slope to 1 gives H / W = Ry / (Rx * median|s|).
    """
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    slopes = np.abs(np.diff(ya) / np.diff(xa))
    slopes = slopes[slopes > 0]
    rx, ry = np.ptp(xa), np.ptp(ya)
    return float(ry / (rx * np.median(slopes)))


def srgb_to_lightness(rgb: np.ndarray) -> np.ndarray:
    """CIE L* (0 = black, 100 = white) of sRGB colors given as floats in [0, 1], shape (..., 3)."""
    c = np.asarray(rgb, dtype=float)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = linear @ np.array([0.2126, 0.7152, 0.0722])            # relative luminance Y (D65)
    f = np.where(y > (6 / 29) ** 3, np.cbrt(y), y / (3 * (6 / 29) ** 2) + 4 / 29)
    return 116 * f - 16


def is_monotone(v: Sequence[float], tol: float = 0.0) -> bool:
    """True if v never decreases by more than tol, or never increases by more than tol."""
    d = np.diff(np.asarray(v, dtype=float))
    return bool((d >= -tol).all() or (d <= tol).all())


RAINBOW_MAPS = {"jet", "hsv", "rainbow", "gist_rainbow", "nipy_spectral", "gist_ncar"}


def lint_axes(ax) -> list[str]:
    """Return human-readable warnings for common ways a matplotlib Axes misleads."""
    from matplotlib.patches import Rectangle

    warnings = []
    bars = [p for p in ax.patches if isinstance(p, Rectangle)]
    if bars:
        bottom, top = ax.get_ylim()
        if bottom > 0 or top < 0:
            warnings.append(f"bar chart value axis starts at {bottom:g}, not 0: bar lengths exaggerate differences")
    if not ax.get_ylabel():
        warnings.append("y axis has no label")
    twins = [o for o in ax.figure.axes if o is not ax and o.get_position().bounds == ax.get_position().bounds]
    if twins:
        warnings.append("a second y axis shares this plot: dual axes let the chart maker choose any apparent relation")
    for im in ax.get_images() + [c for c in ax.collections if hasattr(c, "get_cmap") and c.get_array() is not None]:
        if im.get_cmap().name in RAINBOW_MAPS:
            warnings.append(f"rainbow colormap '{im.get_cmap().name}': lightness is not monotone, so it invents edges")
    if ax.get_yscale() == "log" and "log" not in ax.get_ylabel().lower():
        warnings.append("log-scaled y axis without 'log' in its label")
    return warnings

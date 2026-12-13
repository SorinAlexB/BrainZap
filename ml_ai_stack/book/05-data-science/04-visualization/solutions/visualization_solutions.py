"""Reference solutions for the chapter 5.4 exercises.

Exercise 1 (by hand). Data effect: (150 - 120) / 120 = 0.25. Drawn lengths: 20 and 50,
so the graphic effect is (50 - 20) / 20 = 1.5. Lie factor 1.5 / 0.25 = 6.

Exercise 2 (pick the form).
(a) A line chart: position along a common scale against epoch. A log y scale if the
    loss spans more than a factor of about 10.
(b) A dot plot or bar chart sorted by value, bars from zero: position or length.
    Add error bars over seeds or folds if available.
(c) A 2D histogram or hexbin heat map with a sequential colormap (or a scatter with
    small, transparent points): 100,000 opaque dots overplot into a blob.
(d) A single stacked bar or simple bar chart: length. A pie works for 3 parts but
    angles are decoded less accurately than lengths.

Exercise 3 (what indexing shows). An indexed chart compares relative growth since
the base month on one honest scale: "revenue grew 30%, users 10%". It cannot show
absolute levels or ratios between the two series, and the picture depends on the
base month you choose, so state it.

Exercise 4 (why fewer bins). Scott's width is proportional to the standard deviation,
which heavy tails inflate; Freedman-Diaconis uses the IQR, which ignores the tails.
A larger width means fewer bins, so Scott's rule over-smooths the bulk of heavy-tailed data.

Exercise 5. RdBu and coolwarm pass. PuOr fails symmetry (its orange end is far darker
than its purple end), seismic and bwr fail symmetry, and jet fails all three: its
lightest color is off-center, its upper half gets lighter before it gets darker, and
its two ends differ in lightness by 12.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from honest_charts import is_monotone, lie_factor, srgb_to_lightness


def truncated_lie_factor(first: float, second: float, axis_start: float) -> float:
    """Lie factor of two bars whose value axis starts at axis_start."""
    return lie_factor(first, second, first - axis_start, second - axis_start)


def index_to_100(values: Sequence[float]) -> list[float]:
    """Rescale a positive series so that its first value is 100."""
    first = values[0]
    if first <= 0:
        raise ValueError("first value must be positive")
    return [100 * v / first for v in values]


def scott_bins(x: Sequence[float]) -> int:
    """Number of equal-width bins with Scott's width (24 sqrt(pi) / n)^(1/3) * std (population std, as NumPy)."""
    a = np.asarray(x, dtype=float)
    h = (24 * math.sqrt(math.pi) / a.size) ** (1 / 3) * a.std()
    return max(1, math.ceil((a.max() - a.min()) / h)) if h > 0 else 1


def diverging_ok(name: str, n: int = 21, tol: float = 10) -> bool:
    """True if the colormap is lightest at its center, monotone on each half, and symmetric within tol."""
    import matplotlib

    L = srgb_to_lightness(matplotlib.colormaps[name](np.linspace(0, 1, n))[:, :3])
    mid = n // 2
    centered = int(np.argmax(L)) == mid
    halves = is_monotone(L[: mid + 1]) and is_monotone(L[mid:])
    symmetric = bool(np.max(np.abs(L - L[::-1])) <= tol)
    return centered and halves and symmetric

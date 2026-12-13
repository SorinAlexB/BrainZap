"""Kernel density estimates, hexbin / 2-D density summaries, violin densities, facets and correlation heat maps (chapter 5.10)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage, stats

SQRT_2PI = np.sqrt(2 * np.pi)


def gaussian_kernel(u: np.ndarray) -> np.ndarray:
    """Standard normal density."""
    return np.exp(-0.5 * u ** 2) / SQRT_2PI


def epanechnikov_kernel(u: np.ndarray) -> np.ndarray:
    """0.75 (1 - u^2) on |u| <= 1, else 0: integrates to 1 and has the lowest mean-squared-error for its shape."""
    return np.where(np.abs(u) <= 1, 0.75 * (1 - u ** 2), 0.0)


KERNELS = {"gaussian": gaussian_kernel, "epanechnikov": epanechnikov_kernel}


def kde(x_grid, data, h: float, kernel: str = "gaussian") -> np.ndarray:
    """Kernel density estimate f(x) = 1/(n h) * sum_i K((x - x_i)/h) on a grid."""
    x_grid, data = np.asarray(x_grid, float), np.asarray(data, float)
    u = (x_grid[:, None] - data[None, :]) / h
    return KERNELS[kernel](u).sum(axis=1) / (len(data) * h)


def kde_reflect(x_grid, data, h: float, kernel: str = "gaussian") -> np.ndarray:
    """KDE for data that cannot be negative: add the mirror image of the data about 0 (boundary correction).

    Only meaningful for x_grid >= 0.
    """
    return kde(x_grid, data, h, kernel) + kde(x_grid, -np.asarray(data, float), h, kernel)


def silverman_bandwidth(data) -> float:
    """h = 0.9 * min(s, IQR / 1.34) * n^(-1/5)."""
    data = np.asarray(data, float)
    q75, q25 = np.percentile(data, [75, 25])
    return float(0.9 * min(data.std(ddof=1), (q75 - q25) / 1.34) * len(data) ** (-0.2))


def scott_bandwidth(data) -> float:
    """Normal-reference rule h = 1.06 * s * n^(-1/5)."""
    data = np.asarray(data, float)
    return float(1.06 * data.std(ddof=1) * len(data) ** (-0.2))


def histogram_density(x_grid, data, bins) -> np.ndarray:
    """The histogram as a density estimate: its height at each grid point (density scale, integrates to 1)."""
    heights, edges = np.histogram(data, bins=bins, density=True)
    idx = np.clip(np.searchsorted(edges, x_grid, side="right") - 1, 0, len(heights) - 1)
    out = heights[idx]
    return np.where((x_grid < edges[0]) | (x_grid > edges[-1]), 0.0, out)


def integrate(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoid rule."""
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2)


def n_modes(y: np.ndarray, min_height: float = 0.05) -> int:
    """Number of local maxima of a curve that rise above `min_height` times its maximum."""
    y = np.asarray(y)
    peaks = (y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > min_height * y.max())
    return int(peaks.sum())


def binned_kde2d(points: np.ndarray, bins: int = 80, bandwidth_bins: float = 2.0, extent=None):
    """Fast 2-D Gaussian KDE: count the points on a grid, then smooth the counts.

    Cost grows with the grid size, not with the number of points, so it works for 10^6 points.
    Returns (density on the grid that integrates to 1, x edges, y edges).
    """
    pts = np.asarray(points, float)
    H, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=bins, range=extent)
    dens = ndimage.gaussian_filter(H, bandwidth_bins, mode="constant")
    dens = dens / (dens.sum() * (xe[1] - xe[0]) * (ye[1] - ye[0]))
    return dens, xe, ye


def grid_peaks(dens: np.ndarray, xe: np.ndarray, ye: np.ndarray, k: int = 2, min_separation: int = 8):
    """Locations (x, y) of the k highest well-separated local maxima of a gridded density."""
    mx = ndimage.maximum_filter(dens, size=min_separation)
    cand = np.argwhere((dens == mx) & (dens > 0))
    order = np.argsort(-dens[cand[:, 0], cand[:, 1]])[:k]
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    return [(float(xc[cand[i, 0]]), float(yc[cand[i, 1]])) for i in order]


def facet(df, by: str, plot_fn, ncols: int = 3, figsize_per=(3.0, 2.6)):
    """Small multiples: one panel per level of column `by`, shared x and y axes.

    `plot_fn(ax, sub_df)` draws one panel. Returns (figure, list of axes that hold data).
    """
    import matplotlib.pyplot as plt

    levels = list(df[by].unique())
    ncols = min(ncols, len(levels))
    nrows = int(np.ceil(len(levels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, sharex=True, sharey=True,
                             figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows), squeeze=False)
    used = []
    for ax, lev in zip(axes.ravel(), levels):
        plot_fn(ax, df[df[by] == lev])
        ax.set_title(f"{by} = {lev}")
        used.append(ax)
    for ax in axes.ravel()[len(levels):]:
        ax.set_visible(False)
    return fig, used


def corr_heatmap(ax, corr: np.ndarray, labels, annotate: bool = True):
    """Draw a correlation matrix with a diverging map centred on 0 and limits fixed at -1 and 1."""
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    if annotate:
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(corr[i, j]) > 0.6 else "black")
    return im


DIVERGING_MAPS = {"RdBu", "RdBu_r", "coolwarm", "bwr", "seismic", "PiYG", "PRGn", "BrBG", "RdYlBu", "RdYlBu_r", "Spectral"}


def lint_heatmap(ax) -> list[str]:
    """Warnings for a correlation heat map: colour limits not +-1 or a non-diverging map."""
    notes = []
    for im in ax.get_images():
        lo, hi = im.get_clim()
        if (lo, hi) != (-1.0, 1.0):
            notes.append(f"colour limits are ({lo:g}, {hi:g}), not (-1, 1): colours do not mean the same r in different charts")
        if im.get_cmap().name not in DIVERGING_MAPS:
            notes.append(f"colormap '{im.get_cmap().name}' is not diverging: zero correlation has no neutral colour")
    return notes


def mass_below_zero(data, h: float) -> float:
    """Probability mass a Gaussian KDE puts on x < 0: mean of Phi(-x_i / h)."""
    return float(np.mean(stats.norm.cdf(-np.asarray(data, float) / h)))


def ise_against_normal(h: float, n: int = 300, reps: int = 20, seed: int = 0) -> float:
    """Mean integrated squared error of the Gaussian KDE with bandwidth h, for samples from N(0, 1)."""
    rng = np.random.default_rng(seed)
    g = np.linspace(-5, 5, 801)
    truth = stats.norm.pdf(g)
    errs = [integrate((kde(g, rng.normal(size=n), h) - truth) ** 2, g) for _ in range(reps)]
    return float(np.mean(errs))

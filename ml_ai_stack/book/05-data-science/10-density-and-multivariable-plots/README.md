# 5.10 Densities and plots for many points and many variables

> Track: **Deep** · Time: ~80 min · Prerequisites: [5.3 Exploratory data analysis](../03-exploratory-data-analysis/README.md), [5.4 Visualization that tells the truth](../04-visualization/README.md)
>
> You will be able to: estimate and plot a density with a kernel density estimate and choose its bandwidth, draw big scatter plots as hexagon counts and 2-D densities, choose between box plots and violin plots, and show many variables with facets and a correlation heat map.

**Origin.** Murray Rosenblatt (1956) and Emanuel Parzen (1962) introduced kernel density estimation; Bernard Silverman's book (1986) made the bandwidth rules standard. Hexagonal binning for large scatter plots is due to Carr, Littlefield, Nicholson and Scott (1987). Violin plots, a mirrored density per group, were proposed by Hintze and Nelson (1998). The idea of small multiples conditioned on a variable was developed as *Trellis display* by Richard Becker, William Cleveland and colleagues at Bell Labs in the early 1990s ([Silverman 1986](#references), [Carr et al. 1987](#references), [Hintze and Nelson 1998](#references), [Cleveland 1993](#references)).

## Why this matters

The charts of [5.4](../04-visualization/README.md) work for hundreds of points and a handful of variables. Data science tables have a million rows and fifty columns. A scatter plot of a million points is a solid blob: everything piles up and you cannot see where the data is dense. A box plot of a group hides whether its values pile up at one spot or form two humps. And a single plot cannot hold ten variables. This chapter covers the standard fixes: smooth the data into a density (so a histogram's arbitrary bin edges stop mattering), count points in cells instead of drawing them, mirror a density to compare groups, and tile the plot into small panels that share axes.

## Intuition

A histogram counts points in boxes. Move the box edges and the picture changes. A **kernel density estimate (KDE)** replaces each data point by a small smooth bump and adds the bumps. Where many points sit close together the bumps stack up into a hill; where points are sparse the curve is low. There is no bin edge to choose, only the *width* of the bumps. Narrow bumps give a spiky curve that follows every point (high variance); wide bumps give a smooth blob that hides real structure (high bias). That width, the **bandwidth**, is the one knob.

For a million points in the plane, do the same in two dimensions, but count first: lay a grid over the plane (squares, or hexagons, which have a less visible grid pattern), count the points in each cell, and colour the cells by count. You see density instead of overplotting.

## The idea, precisely

**KDE.** For data x₁, ..., x_n, a kernel K (a density that integrates to 1 and is symmetric about 0) and bandwidth h > 0,

```text
f̂(x) = (1/(n h)) Σᵢ K((x − xᵢ)/h)
```

Each term is a copy of the kernel centred at xᵢ and rescaled to width h, so f̂ integrates to 1. The **Gaussian kernel** is K(u) = e^(−u²/2)/√(2π); the **Epanechnikov kernel** is K(u) = ¾(1 − u²) for |u| ≤ 1 and 0 otherwise. The choice of kernel matters much less than h. A histogram is a crude KDE with a box kernel and fixed edges.

**Choosing h.** The mean squared error of f̂(x) splits into squared bias, which grows with h, and variance, which shrinks with h; a good h balances them, and the best h falls as n^(−1/5). Two rules of thumb assume the data are roughly normal:

```text
Silverman:  h = 0.9 · min(s, IQR/1.34) · n^(−1/5)          Scott:  h = 1.06 · s · n^(−1/5)
```

where s is the sample standard deviation and IQR the interquartile range. The min makes Silverman's rule robust to outliers and to two-humped data; both can over-smooth multimodal data, so try several. The *density scale* (`density=True` in matplotlib) makes the area under the curve 1, so heights are comparable between samples of different sizes; the *count scale* makes heights depend on n.

**Boundary effects.** A Gaussian bump around a point near 0 spills below 0. For a variable that cannot be negative (a waiting time, a price) the KDE puts probability on impossible values and underestimates the density near the boundary. One fix is **reflection**: add the KDE of the mirrored data (−xᵢ) back, which folds the spilled mass into x ≥ 0.

**Violin plots.** A violin shows the KDE of each group, mirrored left and right, with the group's box-plot summary optionally inside. It keeps what a box plot discards: multiple modes, spikes, and the exact shape.

**Facets (small multiples).** To see how a relation changes with a third variable, draw one panel per level of that variable, with the *same axes* in every panel so panels compare directly. Becker and Cleveland's trellis display is this idea.

**Correlation heat map.** Draw the matrix of correlations as coloured cells. Because correlations run from −1 to 1 with a natural centre at 0, use a **diverging colormap** (two hues meeting at a neutral colour) and fix the limits at −1 and +1, so that the same colour always means the same correlation, and print the values in the cells.

## Build it

The functions live in [`src/density_plots.py`](src/density_plots.py).

### Step 1: a KDE from bumps, and the bandwidth as bias against variance

```python
import numpy as np
from scipy import stats

from density_plots import integrate, kde, n_modes, scott_bandwidth, silverman_bandwidth

rng = np.random.default_rng(0)
two_humps = np.concatenate([rng.normal(-3, 1, 300), rng.normal(3, 1, 300)])
grid = np.linspace(-25, 25, 5001)

print(f"{'h':>6} {'modes':>6} {'area under curve':>18}")
for h in (0.05, 0.5, 1.0, 8.0):
    curve = kde(grid, two_humps, h)
    print(f"{h:>6} {n_modes(curve):>6} {integrate(curve, grid):18.4f}")
print(f"Silverman h = {silverman_bandwidth(two_humps):.3f}, Scott h = {scott_bandwidth(two_humps):.3f}  (n = 600)")

g_small = np.linspace(-8, 8, 301)
ours = kde(g_small, two_humps, 0.45)
scipy_kde = stats.gaussian_kde(two_humps, bw_method=0.45 / two_humps.std(ddof=1)).evaluate(g_small)
print("max |ours - scipy gaussian_kde| with the same bandwidth:", float(np.abs(ours - scipy_kde).max()))
print("Epanechnikov area:", round(integrate(kde(grid, two_humps, 1.5, "epanechnikov"), grid), 4))
```

Expected output:

```text
     h  modes   area under curve
  0.05     36             1.0000
   0.5      2             1.0000
   1.0      2             1.0000
   8.0      1             0.9966
Silverman h = 0.795, Scott h = 0.937  (n = 600)
max |ours - scipy gaussian_kde| with the same bandwidth: 3.0531133177191805e-16
Epanechnikov area: 1.0
```

A tiny h gives many spurious modes (the curve chases single points), a huge h merges the two humps into one, and the moderate values show two. The area stays 1 whatever h is. SciPy's `gaussian_kde` takes the bandwidth as a *factor* times the data's standard deviation, so we convert (h = factor × s) to compare.

The bias–variance trade-off can be measured. For samples from a standard normal, whose true density is known, compute the integrated squared error ∫(f̂ − f)² for several h and average over repeated samples:

```python
from density_plots import ise_against_normal

print(f"{'h':>6} {'mean integrated squared error':>32}")
for h in (0.03, 0.1, 0.3, 0.5, 1.0, 2.0):
    print(f"{h:>6} {ise_against_normal(h, n=300, reps=30):32.5f}")
print("Silverman's h for n = 300 normal data is about", round(0.9 * 300 ** -0.2, 3))
```

Expected output:

```text
     h    mean integrated squared error
  0.03                          0.03157
   0.1                          0.00921
   0.3                          0.00300
   0.5                          0.00381
   1.0                          0.02139
   2.0                          0.08242
Silverman's h for n = 300 normal data is about 0.288
```

The error is high at both ends and lowest in the middle, close to what the rule of thumb picks. The histogram, being a KDE with a box kernel and fixed edges, shows the same U-shape as its number of bins changes ([5.4](../04-visualization/README.md) Step 2).

### Step 2: boundary effects for positive data

```python
from density_plots import kde_reflect, mass_below_zero

waits = np.random.default_rng(1).exponential(1.0, 2000)          # waiting times cannot be negative
g_pos = np.linspace(0, 12, 2401)
h_w = 0.3
print(f"share of the plain KDE's mass below zero: {mass_below_zero(waits, h_w):.3f}")
print(f"true density at 0 is 1.000;  plain KDE at 0: {kde(np.array([0.0]), waits, h_w)[0]:.3f};  reflected: {kde_reflect(np.array([0.0]), waits, h_w)[0]:.3f}")
print(f"area on [0, 12]: plain {integrate(kde(g_pos, waits, h_w), g_pos):.3f}, reflected {integrate(kde_reflect(g_pos, waits, h_w), g_pos):.3f}")
```

Expected output:

```text
share of the plain KDE's mass below zero: 0.101
true density at 0 is 1.000;  plain KDE at 0: 0.399;  reflected: 0.798
area on [0, 12]: plain 0.899, reflected 1.000
```

The plain estimate gives about 10% of its probability to negative waiting times and reports a density of 0.40 at 0 where the truth is 1. The reflected estimate has total area 1 on x ≥ 0 and reads 0.80 at the boundary, much closer to the truth (the remaining gap comes from smoothing the sharp jump at 0 with bumps of width 0.3).

### Step 3: many points: hexagon counts and 2-D densities

Two clusters in the plane: a wide one with 30,000 points and, inside it, a tight one with 10,000. A scatter plot paints the tight cluster over the middle of the wide one, and you cannot see that it holds a quarter of the data.

```python
import matplotlib.pyplot as plt

from density_plots import binned_kde2d, grid_peaks

rng2 = np.random.default_rng(0)
wide = rng2.normal([0, 0], [2.0, 2.0], size=(30_000, 2))
tight = rng2.normal([3, 3], [0.25, 0.25], size=(10_000, 2))
cloud = np.vstack([wide, tight])

fig_h, ax_h = plt.subplots()
hb = ax_h.hexbin(cloud[:, 0], cloud[:, 1], gridsize=40, mincnt=1, norm=plt.matplotlib.colors.LogNorm())
counts = hb.get_array().compressed()                     # counts of the non-empty hexagons
print(f"{len(cloud):,} points; hexagons with at least one point: {counts.size}; sum of the counts: {int(counts.sum()):,}")
print(f"busiest hexagon holds {int(counts.max()):,} points; the median hexagon holds {int(np.median(counts))}")
plt.close(fig_h)

H, xedges, yedges = np.histogram2d(cloud[:, 0], cloud[:, 1], bins=40, range=[[-6, 6], [-6, 6]])
print("np.histogram2d grid:", H.shape, "total", int(H.sum()), "(points outside the range [-6, 6] are not counted)")

dens, xe, ye = binned_kde2d(cloud, bins=120, bandwidth_bins=2.0, extent=[[-6, 6], [-6, 6]])
for (px, py) in grid_peaks(dens, xe, ye, k=2):
    print(f"density peak near ({px:+.2f}, {py:+.2f})")
print("area under the 2-D density:", round(float(dens.sum() * (xe[1] - xe[0]) * (ye[1] - ye[0])), 3))
```

Expected output:

```text
40,000 points; hexagons with at least one point: 891; sum of the counts: 40,000
busiest hexagon holds 3,163 points; the median hexagon holds 11
np.histogram2d grid: (40, 40) total 39833 (points outside the range [-6, 6] are not counted)
density peak near (+2.95, +2.95)
density peak near (-0.15, +0.05)
area under the 2-D density: 1.0
```

The hexagon counts add up to the number of points, and the busiest hexagon sits at the tight cluster. The smoothed 2-D density has two peaks: the tight cluster at (3, 3) and the middle of the wide one at (0, 0). The method counts into a grid first and then smooths, so its cost depends on the grid, not on n, which is why it works for millions of points. To draw the three views:

```python
# no-run
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
axes[0].scatter(cloud[:, 0], cloud[:, 1], s=1)                                   # saturates
hb = axes[1].hexbin(cloud[:, 0], cloud[:, 1], gridsize=40, bins="log")            # counts, log colour scale
fig.colorbar(hb, ax=axes[1], label="log10(count)")
axes[2].contourf(np.add.outer(xe[:-1], 0 * ye[:-1]), np.add.outer(0 * xe[:-1], ye[:-1]), dens, levels=12)  # 2-D KDE
plt.show()
```

A log colour scale (`bins="log"`) keeps the sparse hexagons visible next to the very busy ones. Use a sequential colormap whose lightness increases with count ([5.4](../04-visualization/README.md)).

### Step 4: violin plots against box plots

A group of customers' monthly spend: a normal group and a *zero-inflated* group where 45% spend nothing and the rest follow a skewed distribution. A box plot reports a minimum, quartiles and a maximum, and cannot show that nearly half of the values sit exactly at 0.

```python
from density_plots import n_modes

rng3 = np.random.default_rng(2)
steady = rng3.normal(30, 10, 2000).clip(0)
zero_heavy = np.where(rng3.random(2000) < 0.45, 0.0, rng3.lognormal(3.3, 0.4, 2000))
for name, v in [("steady", steady), ("zero-inflated", zero_heavy)]:
    q = np.percentile(v, [0, 25, 50, 75, 100])
    print(f"{name:<14} box plot numbers (min, Q1, median, Q3, max): {np.round(q, 1).tolist()}   share exactly 0: {np.mean(v == 0):.2f}")

grid_v = np.linspace(-20, 120, 1401)
h_v = 3.0
dens_v = kde(grid_v, zero_heavy, h_v)
print(f"zero-inflated KDE: {n_modes(dens_v)} modes; density at 0 is {kde(np.array([0.0]), zero_heavy, h_v)[0]:.4f}, at 25 it is {kde(np.array([25.0]), zero_heavy, h_v)[0]:.4f}")

fig_v, ax_v = plt.subplots()
parts = ax_v.violinplot([steady, zero_heavy], positions=[0, 1], widths=1.0, bw_method=h_v / zero_heavy.std(ddof=1), points=140)
print("violin bodies drawn:", len(parts["bodies"]))
plt.close(fig_v)
```

Expected output:

```text
steady         box plot numbers (min, Q1, median, Q3, max): [0.0, 22.9, 29.7, 36.3, 61.1]   share exactly 0: 0.00
zero-inflated  box plot numbers (min, Q1, median, Q3, max): [0.0, 0.0, 15.2, 28.2, 121.4]   share exactly 0: 0.46
zero-inflated KDE: 2 modes; density at 0 is 0.0618, at 25 it is 0.0200
violin bodies drawn: 2
```

The zero-inflated group's box has its minimum and lower quartile both at 0 and a median of 15, which a smoothly skewed group squeezed against 0 could also produce: the five numbers cannot tell the two apart. The density shows two modes (the spike at 0 and the hump near 25) and the violin draws both. Each violin body is the group's KDE with the chosen bandwidth, mirrored; Matplotlib takes the bandwidth as a factor times the standard deviation, as SciPy does. The test file checks that a violin's outline equals `kde` with the same bandwidth.

### Step 5: facets and a correlation heat map

```python
import pandas as pd

from density_plots import corr_heatmap, facet, lint_heatmap

rng4 = np.random.default_rng(3)
n4 = 600
region = rng4.choice(["north", "south", "east"], n4)
x4 = rng4.normal(size=n4)
slope = {"north": 1.5, "south": 0.2, "east": -1.0}
sales = pd.DataFrame({"region": region, "ad": x4, "revenue": [slope[r] for r in region] * x4 + rng4.normal(0, 0.5, n4)})

fig_f, panels = facet(sales, "region", lambda ax, d: ax.scatter(d["ad"], d["revenue"], s=4), ncols=3)
print("panels:", len(panels), [ax.get_title() for ax in panels])
print("all panels share x limits:", len({ax.get_xlim() for ax in panels}) == 1, " and y limits:", len({ax.get_ylim() for ax in panels}) == 1)
pooled = np.corrcoef(sales["ad"], sales["revenue"])[0, 1]
within = {r: round(float(np.corrcoef(d["ad"], d["revenue"])[0, 1]), 2) for r, d in sales.groupby("region")}
print(f"pooled correlation {pooled:+.2f}; within region {within}")
plt.close(fig_f)

wide_df = pd.DataFrame(rng4.normal(size=(300, 4)), columns=["a", "b", "c", "d"])
wide_df["e"] = 0.8 * wide_df["a"] + 0.6 * rng4.normal(size=300)
corr = wide_df.corr().to_numpy()
fig_c, ax_c = plt.subplots()
corr_heatmap(ax_c, corr, list(wide_df.columns))
print("colour limits:", ax_c.get_images()[0].get_clim(), " colormap:", ax_c.get_images()[0].get_cmap().name, " lint:", lint_heatmap(ax_c))
fig_bad, ax_bad = plt.subplots()
ax_bad.imshow(corr, cmap="viridis")
print("a default heat map's problems:", len(lint_heatmap(ax_bad)))
print("corr(a, e) =", round(float(corr[0, 4]), 2))
plt.close(fig_c); plt.close(fig_bad)
```

Expected output:

```text
panels: 3 ['region = east', 'region = north', 'region = south']
all panels share x limits: True  and y limits: True
pooled correlation +0.21; within region {'east': -0.92, 'north': 0.96, 'south': 0.4}
colour limits: (-1.0, 1.0)  colormap: RdBu_r  lint: []
a default heat map's problems: 2
corr(a, e) = 0.78
```

The pooled correlation is only +0.21 because the regions have opposite slopes that partly cancel, while within the regions it is −0.92, +0.96 and +0.40. The facets reveal it and the single pooled plot hides it, the same pattern as Simpson's paradox ([5.3](../03-exploratory-data-analysis/README.md)). The heat map helper fixes the colour limits at ±1 and a diverging colormap, and the lint function flags a default heat map that violates both. For many variables the cell values can be replaced by ellipses whose shape follows the correlation, a variant that is quick to read; the principle (diverging colours centred on 0 with fixed limits) is the same.

## Use it

SciPy, scikit-learn and Matplotlib all implement these. Seaborn (not installed here) wraps them in one call: `sns.kdeplot`, `sns.violinplot`, `sns.FacetGrid` and `sns.heatmap`.

```python
from sklearn.neighbors import KernelDensity

h_u = 0.45
for kernel in ("gaussian", "epanechnikov"):
    sk = KernelDensity(kernel=kernel, bandwidth=h_u).fit(two_humps.reshape(-1, 1))
    sk_density = np.exp(sk.score_samples(g_small.reshape(-1, 1)))
    print(f"{kernel:<13} scikit-learn KernelDensity vs ours, max difference: {np.abs(sk_density - kde(g_small, two_humps, h_u, kernel)).max():.2e}")

print("scipy gaussian_kde default (Scott) factor:", round(stats.gaussian_kde(two_humps).factor, 4), "= n^(-1/5) =", round(600 ** -0.2, 4))
print("np.histogram density=True integrates to 1:", round(float((np.histogram(two_humps, bins=20, density=True)[0] * np.diff(np.histogram_bin_edges(two_humps, 20))).sum()), 4))
```

Expected output:

```text
gaussian      scikit-learn KernelDensity vs ours, max difference: 1.61e-15
epanechnikov  scikit-learn KernelDensity vs ours, max difference: 6.66e-16
scipy gaussian_kde default (Scott) factor: 0.2782 = n^(-1/5) = 0.2782
np.histogram density=True integrates to 1: 1.0
```

SciPy's default "scott" factor is n^(−1/5) times the standard deviation, which is about 6% narrower than the 1.06 s n^(−1/5) of Scott's normal-reference rule above. scikit-learn's `KernelDensity` returns the log density and supports several kernels; its values equal ours.

## Common mistakes

- **Trusting one bandwidth.** The default rules assume roughly normal data and can over-smooth a multimodal sample. Look at a few bandwidths and see whether the features that matter survive all of them.
- **Reading a KDE as more informative than the data.** A smooth curve invites you to believe in fine detail. With few points, small bumps are noise.
- **Letting a density spill past a natural boundary.** For positive data, reflect or transform (a log scale) instead of plotting probability below zero.
- **Comparing violins that were scaled differently.** Violins can be scaled to equal area, equal width or width proportional to the count; say which, and do not compare heights across plots with different scales.
- **Scatter-plotting a million points.** The picture records only the extent of the data. Use hexagon or 2-D density counts, with a log colour scale, or a random subsample.
- **Facets with free axes.** Panels with different limits cannot be compared by eye. Share the axes unless the ranges differ by orders of magnitude, and then say so.
- **A rainbow or sequential colormap for correlations.** Use a diverging map centred on 0 with limits fixed at −1 and +1.

## Summary

- A KDE f̂(x) = (1/(nh)) Σ K((x − xᵢ)/h) smooths data into a density that integrates to 1. The bandwidth h trades bias for variance, with Silverman's rule h = 0.9 min(s, IQR/1.34) n^(−1/5) as a starting point; the kernel hardly matters.
- Reflect, or log-transform, positive data to avoid mass below the boundary.
- For large n, count into hexagons or a grid (log colours) or use a binned 2-D KDE, and read the peaks; a scatter plot saturates.
- Violin plots show each group's mirrored KDE and keep spikes and modes that box plots hide.
- Use facets with shared axes to condition on a variable, and a diverging colormap fixed at ±1 for correlation heat maps.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Rosenblatt, M. (1956). Remarks on some nonparametric estimates of a density function. *Annals of Mathematical Statistics*, 27(3), 832–837. https://doi.org/10.1214/aoms/1177728190
- Parzen, E. (1962). On estimation of a probability density function and mode. *Annals of Mathematical Statistics*, 33(3), 1065–1076. https://doi.org/10.1214/aoms/1177704472
- Silverman, B. W. (1986). *Density Estimation for Statistics and Data Analysis*. Chapman and Hall.
- Carr, D. B., Littlefield, R. J., Nicholson, W. L., Scott, J. S. (1987). Scatterplot matrix techniques for large N. *Journal of the American Statistical Association*, 82(398), 424–436. https://doi.org/10.1080/01621459.1987.10478445
- Hintze, J. L., Nelson, R. D. (1998). Violin plots: a box plot-density trace synergism. *The American Statistician*, 52(2), 181–184. https://doi.org/10.1080/00031305.1998.10480559
- Cleveland, W. S. (1993). *Visualizing Data*. Hobart Press. (Trellis display.)
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists* (1st ed.). O'Reilly. Chapter 1, sections "Density Plots and Estimates" and "Correlation"; Chapter 1, "Exploring Two or More Variables" (hexagonal binning and contours, violin plots, conditioning).
- Matplotlib documentation: `hexbin`, `violinplot`, `imshow`. https://matplotlib.org/stable/

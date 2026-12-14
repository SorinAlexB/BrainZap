# 5.4 Visualization that tells the truth

> Track: **Core** · Time: ~60 min · Prerequisites: [5.3 Exploratory data analysis](../03-exploratory-data-analysis/README.md)
>
> You will be able to: pick a chart whose visual encoding matches the data, compute how much a chart exaggerates (the lie factor), choose histogram bins and aspect ratios with a rule instead of by taste, pick colormaps whose lightness follows the data, and lint a matplotlib chart for the classic distortions.

**Origin.** William Playfair published the first line and bar charts of economic data in *The Commercial and Political Atlas* (1786). Edward Tufte defined the "lie factor" and the principle of graphical integrity in *The Visual Display of Quantitative Information* ([Tufte 2001](#references), first edition 1983). William Cleveland and Robert McGill measured experimentally how accurately people decode position, length, angle and area ([Cleveland and McGill 1984](#references)).

## Why this matters

You will make charts to decide things: which model to ship, whether a feature drifted, whether training has converged. A bar chart of two accuracies, 91.2% and 91.6%, with the axis starting at 91% makes a 0.4-point difference look like a tripling (bars of 0.2 and 0.6 points). A loss curve on a linear scale can look flat while the loss is still falling several-fold; the same curve on a log scale shows it. A heat map in the rainbow colormap draws sharp yellow bands where the data is smooth. None of these is a lie in the numbers, but each leads a reader, often yourself, to the wrong decision.

## Intuition

A chart maps each number to a visual quantity: a position, a length, an angle, an area, a color. The reader then decodes the visual quantity back into a number. A chart is honest when that round trip returns roughly the number you started with, and when every non-obvious mapping (a log axis, a truncated axis, a color scale) is labeled.

Two consequences follow, and between them they explain most chart rules:

- **Use the visual quantity people decode best.** Cleveland and McGill found that judgments of position along a common scale are the most accurate, then length, then angle and slope, with area, volume and color intensity far behind. That is why a dot plot or bar chart beats a pie chart, and a pie chart beats a bubble chart, for comparing values.
- **The visual quantity must be proportional to the value it encodes.** A bar encodes its value by its *length*, so its length must start at zero. A line chart encodes values by *position*, so it may zoom in on the range of the data, as long as the axis is labeled.

## The idea, precisely

**Lie factor** ([Tufte 2001](#references)). For a change from a first value to a second value,

```text
effect in data      = (second − first) / first
effect in graphic   = (drawn second − drawn first) / drawn first
lie factor          = effect in graphic / effect in data
```

where "drawn" is the size of the visual element (length, area). An honest chart has a lie factor near 1. Tufte suggested that values outside roughly 0.95 to 1.05 indicate substantial distortion.

Two common sources:

- **Truncated bar axis.** With the value axis starting at a instead of 0, a bar of value v has drawn length v − a. For values 50 and 52 and a = 49, the data changes by 4% and the drawn length by (3 − 1)/1 = 200%, a lie factor of 50.
- **Area for a one-dimensional quantity.** If an icon is scaled by k in both width and height to show a value k times larger, its area grows by k². For k = 2, the effect in graphic is 3 against 1 in the data: lie factor 3.

**Histogram bins.** A histogram's shape depends on its bin width h. Too wide hides structure (two peaks merge into one); too narrow shows noise. Two standard rules for n values:

```text
Sturges (1926)             bins = ⌈log₂ n⌉ + 1
Freedman–Diaconis (1981)   h = 2 · IQR · n^(−1/3),   bins = ⌈(max − min) / h⌉
```

Sturges' rule assumes roughly normal data and gives too few bins for large n; Freedman–Diaconis uses the IQR, so it is robust to outliers and adapts to the spread of the bulk of the data ([Freedman and Diaconis 1981](#references)). Whatever rule you use, try a few widths: a feature that appears at only one bin width is probably noise.

**Aspect ratio: banking to 45°.** The slopes we see in a line chart depend on the box's height-to-width ratio, which is a free choice. Cleveland showed that slope differences are judged most accurately when the segments' slopes average around 45° ([Cleveland, McGill and McGill 1988](#references)). If the data ranges are R_x and R_y and the plot is W wide and H high, a segment with data slope s is drawn with slope s · (H/R_y)/(W/R_x). Requiring the median absolute drawn slope to be 1 gives

```text
H / W = R_y / (R_x · median |sᵢ|)
```

**Color.** Choose the colormap by the data's job:

- **Sequential** (magnitude, low to high): one hue, light to dark, with **lightness monotone** in the value. Examples: `viridis`, `cividis`, `Blues`.
- **Diverging** (a meaningful midpoint, such as zero correlation or no change): two hues meeting at a neutral light color. Example: `RdBu`.
- **Qualitative** (categories): distinct hues of similar lightness, used in a fixed order. Example: `tab10`.

Lightness is what our eyes read as "more". It is measured by CIE L* (0 black, 100 white), computed from a color's luminance. The rainbow map `jet` rises and falls in lightness, so equal steps in the data look unequal and its bright cyan and yellow bands look like edges that the data does not have ([Borland and Taylor 2007](#references)). `viridis`, matplotlib's default since version 2.0, was designed so that its lightness rises steadily and it stays readable in grayscale and for the common forms of color-vision deficiency.

**Uncertainty.** An error bar must say what it is. One standard deviation (SD) describes spread of the data; one standard error (SE = SD/√n) describes uncertainty of a mean; a 95% confidence interval is about ±2 SE for large n and wider for small n ([3.10 Confidence intervals](../../03-probability-and-statistics/10-confidence-intervals/README.md)). The same data gives three very different bars.

**Dual axes.** Two y-axes with independent scales on one plot let the chart maker make any two series appear to cross, track, or diverge by choosing the two ranges. Put the series in two aligned panels, or index both to 100 at a common start.

## Build it

The functions live in [`src/honest_charts.py`](src/honest_charts.py).

### Step 1: compute the lie factor

```python
from honest_charts import drawn_bar_lengths, lie_factor

values = [50, 52]
for start in [0, 40, 49]:
    drawn = drawn_bar_lengths(values, axis_start=start)
    print(f"axis starts at {start:2d}: drawn lengths {drawn}, lie factor {lie_factor(*values, *drawn):.1f}")

# An icon scaled by 2 in width and height to show a value that doubled.
print("doubled icon, area lie factor:", lie_factor(1, 2, 1 * 1, 2 * 2))
```

Expected output:

```text
axis starts at  0: drawn lengths [50, 52], lie factor 1.0
axis starts at 40: drawn lengths [10, 12], lie factor 5.0
axis starts at 49: drawn lengths [1, 3], lie factor 50.0
doubled icon, area lie factor: 3.0
```

The zero-based chart is exact. Every unit you cut from the bottom of the axis multiplies the exaggeration.

### Step 2: the same data, three bin counts

A mixture of two groups: 400 values around 0 and 200 around 2.2. We print text histograms so the shapes are visible in any terminal.

```python
import numpy as np
from honest_charts import freedman_diaconis_bins, sturges_bins

rng = np.random.default_rng(2)
x = np.concatenate([rng.normal(0, 1, 400), rng.normal(2.2, 0.4, 200)])


def text_hist(data, bins):
    counts, edges = np.histogram(data, bins=bins)
    for c, lo in zip(counts, edges[:-1]):
        print(f"{lo:6.2f} | {'#' * int(c // 5)}")


print("5 bins")
text_hist(x, 5)
fd = freedman_diaconis_bins(x)
print(f"Freedman-Diaconis: {fd} bins (Sturges would give {sturges_bins(len(x))})")
text_hist(x, fd)
```

Expected output:

```text
5 bins
 -2.69 | ######
 -1.46 | ##########################
 -0.24 | ##################################
  0.98 | ##################################
  2.20 | ##################
Freedman-Diaconis: 12 bins (Sturges would give 11)
 -2.69 | 
 -2.18 | ###
 -1.67 | ######
 -1.16 | ############
 -0.65 | #############
 -0.14 | ###############
  0.37 | ##############
  0.88 | ########
  1.39 | #############
  1.90 | #####################
  2.40 | #########
  2.91 | #
```

With 5 bins there is one broad hump. With the Freedman–Diaconis width a dip appears and the second group stands out as its own peak. Five bins was not "wrong data", just a resolution too low to show the structure.

### Step 3: choose the aspect ratio

```python
from honest_charts import bank_to_45

months = np.arange(120)
series = 0.05 * months + np.sin(2 * np.pi * months / 12)       # a trend plus a yearly cycle
ratio = bank_to_45(months, series)
print(f"banked aspect ratio H/W = {ratio:.3f}: for a 10-inch-wide plot, {10 * ratio:.1f} inches high")

drawn = np.abs(np.diff(series)) * ratio * np.ptp(months) / np.ptp(series)
print(f"median drawn slope after banking: {np.median(drawn):.3f} (1.000 means 45 degrees)")
```

Expected output:

```text
banked aspect ratio H/W = 0.189: for a 10-inch-wide plot, 1.9 inches high
median drawn slope after banking: 1.000 (1.000 means 45 degrees)
```

A wide, short plot is what this rule asks for here: the series wiggles quickly over a long time axis. Drawn as a square, the yearly cycle would look like a stack of near-vertical spikes and you could not compare the slopes of the rises and falls.

### Step 4: measure a colormap's lightness

```python
import matplotlib
from honest_charts import is_monotone, srgb_to_lightness

for name in ["jet", "viridis", "cividis", "gray"]:
    rgb = matplotlib.colormaps[name](np.linspace(0, 1, 11))[:, :3]
    L = srgb_to_lightness(rgb)
    print(f"{name:8s} L* = {np.round(L).astype(int).tolist()}  monotone: {is_monotone(L)}")
```

Expected output:

```text
jet      L* = [13, 30, 42, 68, 90, 90, 94, 82, 63, 51, 25]  monotone: False
viridis  L* = [15, 23, 32, 39, 47, 54, 62, 69, 76, 84, 91]  monotone: True
cividis  L* = [14, 22, 30, 37, 44, 52, 59, 67, 74, 83, 91]  monotone: True
gray     L* = [0, 9, 21, 32, 43, 54, 63, 73, 82, 91, 100]  monotone: True
```

`jet` starts dark, peaks at about 94 in the middle (cyan-yellow), and falls back to 25 at the top: the lowest and the highest values look almost equally dark, and the brightest band falls in the middle of the range. `viridis` and `cividis` rise steadily, like the gray ramp.

### Step 5: lint a chart

`lint_axes` inspects a matplotlib `Axes` for four of the distortions above: a bar chart whose value axis does not include 0, a missing value-axis label, a twin y-axis, and a rainbow colormap. It is a few lines of code per check.

```python
import matplotlib.pyplot as plt
from honest_charts import lint_axes

fig, ax = plt.subplots()
ax.bar(["model A", "model B"], [91.2, 91.6])
ax.set_ylim(91, 91.7)
for w in lint_axes(ax):
    print("-", w)

ax.set_ylim(0, 100)
ax.set_ylabel("test accuracy (%)")
print("after fixing:", lint_axes(ax))
plt.close(fig)
```

Expected output:

```text
- bar chart value axis starts at 91, not 0: bar lengths exaggerate differences
- y axis has no label
after fixing: []
```

## Use it

Below, four common chart choices drawn twice: misleading on the left, honest on the right. We run the linter on every panel.

```python
rng = np.random.default_rng(0)
seeds_a = 91.2 + rng.normal(0, 0.3, 5)                  # accuracy of model A over 5 random seeds
seeds_b = 91.6 + rng.normal(0, 0.3, 5)
epochs = np.arange(1, 41)
loss = 2.0 * np.exp(-epochs / 8) * (1 + 0.03 * rng.normal(size=40)) + 0.01
grid = np.add.outer(np.linspace(-2, 2, 60) ** 2, np.linspace(-2, 2, 60) ** 2)

fig, axes = plt.subplots(3, 2, figsize=(10, 10))
# Row 1: two model accuracies.
axes[0, 0].bar(["A", "B"], [seeds_a.mean(), seeds_b.mean()])
axes[0, 0].set_ylim(91, 92)
axes[0, 0].set_title("Truncated: B looks far better")
means = [seeds_a.mean(), seeds_b.mean()]
from scipy import stats
half = [stats.t.ppf(0.975, 4) * s.std(ddof=1) / np.sqrt(5) for s in (seeds_a, seeds_b)]
axes[0, 1].errorbar([0, 1], means, yerr=half, fmt="o", capsize=6)
axes[0, 1].plot(np.zeros(5), seeds_a, ".", color="gray")
axes[0, 1].plot(np.ones(5), seeds_b, ".", color="gray")
axes[0, 1].set_xticks([0, 1], ["A", "B"])
axes[0, 1].set_xlim(-0.5, 1.5)
axes[0, 1].set(title="Mean and 95% CI over 5 seeds", ylabel="test accuracy (%)")
# Row 2: a loss curve.
axes[1, 0].plot(epochs, loss)
axes[1, 0].set(title="Linear scale: flat after epoch 20?", ylabel="loss", xlabel="epoch")
axes[1, 1].semilogy(epochs, loss)
axes[1, 1].set(title="Log scale: still improving", ylabel="loss (log scale)", xlabel="epoch")
# Row 3: a smooth bowl as a heat map.
im0 = axes[2, 0].imshow(grid, cmap="jet")
axes[2, 0].set(title="jet: bands that are not in the data", ylabel="y")
im1 = axes[2, 1].imshow(grid, cmap="viridis")
axes[2, 1].set(title="viridis: lightness follows value", ylabel="y")
fig.colorbar(im1, ax=axes[2, 1], label="x² + y²")
fig.tight_layout()

print(f"means A {means[0]:.2f}, B {means[1]:.2f}; 95% CI half-widths {half[0]:.2f}, {half[1]:.2f}")
print(f"loss at epoch 20: {loss[19]:.3f}, at epoch 40: {loss[39]:.3f}")
for (r, c), a in np.ndenumerate(axes):
    print(f"panel ({r},{c}):", lint_axes(a) or "ok")
plt.show()
```

Expected output:

```text
means A 91.21, B 91.64; 95% CI half-widths 0.16, 0.41
loss at epoch 20: 0.175, at epoch 40: 0.024
panel (0,0): ['bar chart value axis starts at 91, not 0: bar lengths exaggerate differences', 'y axis has no label']
panel (0,1): ok
panel (1,0): ok
panel (1,1): ok
panel (2,0): ["rainbow colormap 'jet': lightness is not monotone, so it invents edges"]
panel (2,1): ok
```

The linter flags the truncated bars and the rainbow map and finds nothing in the honest panels. It does not catch everything. The linear-scale loss curve passes every automatic check and still misleads: after epoch 20 it looks flat, yet the loss falls from 0.175 to 0.024 between epochs 20 and 40, a factor of 7, which the log-scale panel shows as a line that keeps descending. The honest accuracy panel also shows the five individual seeds and a 95% confidence interval for each mean: ±0.16 for A and ±0.41 for B. The intervals overlap, so five seeds do not settle whether B is better; the truncated bars hid that question entirely. (Overlapping intervals are not a formal test; [5.6 Experiment design and A/B testing](../06-experiments-and-ab-testing/README.md) covers how to test such a difference.)

A short checklist to run on every chart, automatic or not:

1. Does each bar start at zero? Is each truncated position axis labeled with its range?
2. Is the encoding the most accurate one available (position before length before angle before area)?
3. Would the conclusion survive a different bin width, aspect ratio, or axis scale?
4. Does each error bar say whether it is SD, SE, or a confidence interval, and over what (seeds, folds, users)?
5. Is there one y-axis? Is the colormap sequential, diverging, or qualitative to match the data?

## Common mistakes

- **Bars that do not start at zero.** Length encodes value; cut the axis and you multiply differences. If the differences are too small to see from zero, use a dot plot with a labeled, zoomed axis, or plot the differences themselves.
- **Unlabeled error bars.** SD, SE and 95% CI differ by factors of √n and about 2. Say which one, and how many runs it is over.
- **Rainbow colormaps for magnitudes.** They create false boundaries and fail in grayscale and for color-blind readers. Use `viridis` or `cividis`; use a diverging map only when the midpoint means something.
- **Dual y-axes.** The apparent relation between the two lines is set by two arbitrary ranges. Use two panels or index both series.
- **One histogram, one conclusion.** Bin width can create or hide peaks. Check two or three widths or overlay a density estimate.

## Summary

- A chart is honest when the visual quantity is proportional to the value it encodes and every unusual mapping is labeled. Tufte's lie factor measures the violation.
- People decode position best, then length, then angle, with area and color far behind: prefer dot plots and bars to pies and bubbles.
- Bars must start at zero; lines may zoom if labeled; areas exaggerate by the square of the scale factor.
- Choose bins (Freedman–Diaconis) and aspect ratio (bank to 45°) with a rule, then check that the conclusion survives alternatives.
- Sequential data needs a colormap with monotone lightness; label every error bar with what it measures.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Playfair, W. (1786). *The Commercial and Political Atlas*. London.
- Tufte, E. R. (2001). *The Visual Display of Quantitative Information*, 2nd ed. Graphics Press. (First edition 1983.)
- Cleveland, W. S., McGill, R. (1984). Graphical perception: theory, experimentation, and application to the development of graphical methods. *Journal of the American Statistical Association*, 79(387), 531–554. https://doi.org/10.1080/01621459.1984.10478080
- Cleveland, W. S., McGill, M. E., McGill, R. (1988). The shape parameter of a two-variable graph. *Journal of the American Statistical Association*, 83(402), 289–300. https://doi.org/10.1080/01621459.1988.10478598
- Freedman, D., Diaconis, P. (1981). On the histogram as a density estimator: L2 theory. *Zeitschrift für Wahrscheinlichkeitstheorie und verwandte Gebiete*, 57(4), 453–476. https://doi.org/10.1007/BF01025868
- Sturges, H. A. (1926). The choice of a class interval. *Journal of the American Statistical Association*, 21(153), 65–66. https://doi.org/10.1080/01621459.1926.10502161
- Borland, D., Taylor, R. M. (2007). Rainbow color map (still) considered harmful. *IEEE Computer Graphics and Applications*, 27(2), 14–17. https://doi.org/10.1109/MCG.2007.323435
- Smith, N., van der Walt, S. (2015). A better default colormap for matplotlib. SciPy 2015 talk; see the matplotlib documentation "Choosing Colormaps". https://matplotlib.org/stable/users/explain/colors/colormaps.html
- Bruce, P., Bruce, A. (2017). *Practical Statistics for Data Scientists*. O'Reilly. Chapter 1 (histograms, box plots, density plots).

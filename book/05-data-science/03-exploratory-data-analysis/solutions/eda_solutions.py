"""Reference solutions for the chapter 5.3 exercises.

Exercise 1 (by hand). Sorted data 2, 4, 4, 5, 7, 9, 30, n = 7.
Mean = 61 / 7 = 8.714. Median = 5 (the 4th value).
Q1: h = 6 * 0.25 = 1.5 -> 4 + 0.5 * (4 - 4) = 4. Q3: h = 4.5 -> 7 + 0.5 * (9 - 7) = 8.
IQR = 4. Absolute deviations from 5: 3, 1, 1, 0, 2, 4, 25 -> sorted 0, 1, 1, 2, 3, 4, 25, MAD = 2.
Replacing 30 by 3,000 changes only the mean (to 3,031 / 7 = 433.0). The median, quartiles,
IQR and MAD do not depend on how large the largest value is, only on its rank.

Exercise 2 (why Spearman is unchanged). log is strictly increasing, so it preserves the
order of the y values and therefore their ranks. Spearman's rho depends only on ranks.

Exercise 5 (explanation). The mean breaks with a single bad value (1/n = 0.01): one value
of 1e9 moves the mean to about 1e7. The 10% trimmed mean drops the 10 largest values, so it
survives 10 bad values and breaks at 11/100 = 0.11. The median breaks only when bad values
fill the middle position, at 50/100 = 0.5 for n = 100 with linear interpolation (the median
averages the sorted values at 0-based positions 49 and 50, and position 50 becomes bad
when k = 50). The
theoretical breakdown points are 0, alpha (here 0.1), and 1/2.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from eda_stats import pearson, spearman


def log_changes_pearson_not_spearman(x: Sequence[float], y: Sequence[float]) -> tuple[float, float, float, float]:
    """(r(x, y), r(x, log y), rho(x, y), rho(x, log y)) for positive y."""
    logy = [math.log(v) for v in y]
    return pearson(x, y), pearson(x, logy), spearman(x, y), spearman(x, logy)


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-a for data without ties: (concordant - discordant) / (n choose 2)."""
    n = len(x)
    score = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (x[i] - x[j]) * (y[i] - y[j])
            score += (s > 0) - (s < 0)
    return score / (n * (n - 1) / 2)


def simpson_reversal(df: pd.DataFrame) -> bool:
    """True if one treatment wins in every stratum but the other wins when strata are pooled."""
    a, b = sorted(df["treatment"].unique())
    agg = df.groupby(["stratum", "treatment"])[["success", "patients"]].sum()
    rate = (agg["success"] / agg["patients"]).unstack("treatment")
    pooled = df.groupby("treatment")[["success", "patients"]].sum()
    pooled_rate = pooled["success"] / pooled["patients"]
    a_wins_all = bool((rate[a] > rate[b]).all())
    b_wins_all = bool((rate[b] > rate[a]).all())
    return (a_wins_all and pooled_rate[b] > pooled_rate[a]) or (b_wins_all and pooled_rate[a] > pooled_rate[b])


def empirical_breakdown(stat: Callable[[np.ndarray], float], n: int = 100, bad: float = 1e9,
                        threshold: float = 1e6) -> float:
    """Smallest fraction k/n of largest values replaced by `bad` that pushes stat above threshold."""
    x = np.sort(np.random.default_rng(0).standard_normal(n))
    for k in range(n + 1):
        y = x.copy()
        if k:
            y[n - k:] = bad
        if stat(y) > threshold:
            return k / n
    return 1.0

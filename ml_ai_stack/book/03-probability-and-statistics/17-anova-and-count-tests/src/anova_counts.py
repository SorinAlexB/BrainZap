"""ANOVA, resampled chi-square and Fisher's exact test, from scratch (chapter 3.17)."""
from __future__ import annotations

from math import comb

import numpy as np
from scipy import stats


def anova_oneway(groups) -> dict:
    """One-way ANOVA table for a list of 1-D samples.

    Returns a dict with grand_mean, ss_between, ss_within, ss_total, df_between, df_within,
    ms_between, ms_within, F and p (upper tail of the F distribution).
    """
    groups = [np.asarray(g, dtype=float) for g in groups]
    all_y = np.concatenate(groups)
    n, k = all_y.size, len(groups)
    grand = all_y.mean()
    ss_between = float(sum(len(g) * (g.mean() - grand) ** 2 for g in groups))
    ss_within = float(sum(((g - g.mean()) ** 2).sum() for g in groups))
    df_b, df_w = k - 1, n - k
    ms_b, ms_w = ss_between / df_b, ss_within / df_w
    F = ms_b / ms_w
    return {"grand_mean": float(grand), "ss_between": ss_between, "ss_within": ss_within,
            "ss_total": float(((all_y - grand) ** 2).sum()), "df_between": df_b, "df_within": df_w,
            "ms_between": ms_b, "ms_within": ms_w, "F": float(F), "p": float(stats.f.sf(F, df_b, df_w))}


def perm_anova(groups, n_perm: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Permutation test for "all group means are equal".

    Pools the data, re-deals it into groups of the original sizes and uses the between-group
    sum of squares as the statistic. Returns (observed statistic, p-value).
    """
    groups = [np.asarray(g, dtype=float) for g in groups]
    sizes = np.array([len(g) for g in groups])
    cuts = np.cumsum(sizes)[:-1]
    pooled = np.concatenate(groups)
    grand = pooled.mean()

    def stat(parts):
        return sum(len(g) * (g.mean() - grand) ** 2 for g in parts)

    observed = stat(groups)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        count += stat(np.split(rng.permutation(pooled), cuts)) >= observed - 1e-12
    return float(observed), float((count + 1) / (n_perm + 1))


def anova_twoway_balanced(y, a, b) -> dict:
    """Two-way ANOVA with interaction for a balanced design (equal cell counts).

    Returns {"A": (ss, df, ms, F, p), "B": ..., "A:B": ..., "Residual": (ss, df, ms)}.
    """
    y, a, b = np.asarray(y, float), np.asarray(a), np.asarray(b)
    la, lb = sorted(set(a.tolist())), sorted(set(b.tolist()))
    cell = np.array([[y[(a == i) & (b == j)].mean() for j in lb] for i in la])
    counts = {(i, j): int(((a == i) & (b == j)).sum()) for i in la for j in lb}
    m = set(counts.values())
    if len(m) != 1:
        raise ValueError("design is not balanced")
    m = m.pop()
    grand = y.mean()
    row = cell.mean(axis=1)
    col = cell.mean(axis=0)
    ss_a = len(lb) * m * ((row - grand) ** 2).sum()
    ss_b = len(la) * m * ((col - grand) ** 2).sum()
    ss_ab = m * ((cell - row[:, None] - col[None, :] + grand) ** 2).sum()
    ss_e = sum(((y[(a == i) & (b == j)] - cell[r, c]) ** 2).sum()
               for r, i in enumerate(la) for c, j in enumerate(lb))
    df_a, df_b = len(la) - 1, len(lb) - 1
    df_ab, df_e = df_a * df_b, len(la) * len(lb) * (m - 1)
    ms_e = ss_e / df_e
    out = {"Residual": (float(ss_e), df_e, float(ms_e))}
    for name, ss, df in [("A", ss_a, df_a), ("B", ss_b, df_b), ("A:B", ss_ab, df_ab)]:
        F = (ss / df) / ms_e
        out[name] = (float(ss), df, float(ss / df), float(F), float(stats.f.sf(F, df, df_e)))
    return out


def cell_means(y, a, b):
    """Matrix of cell means (rows: levels of a, columns: levels of b), for an interaction plot."""
    y, a, b = np.asarray(y, float), np.asarray(a), np.asarray(b)
    la, lb = sorted(set(a.tolist())), sorted(set(b.tolist()))
    return np.array([[y[(a == i) & (b == j)].mean() for j in lb] for i in la])


def expected_counts(table) -> np.ndarray:
    """Expected counts under independence: row total * column total / grand total."""
    t = np.asarray(table, dtype=float)
    return np.outer(t.sum(axis=1), t.sum(axis=0)) / t.sum()


def pearson_residuals(table) -> np.ndarray:
    """(O - E) / sqrt(E) for every cell; their squares sum to the chi-square statistic."""
    t = np.asarray(table, dtype=float)
    e = expected_counts(t)
    return (t - e) / np.sqrt(e)


def chi2_statistic(table) -> float:
    """Pearson chi-square statistic of a contingency table."""
    return float((pearson_residuals(table) ** 2).sum())


def perm_chi2(table, n_perm: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Resampling p-value for independence in a contingency table.

    Expand the table to one (row label, column label) pair per observation, shuffle the column
    labels, rebuild the table, recompute chi-square. Returns (statistic, p).
    """
    t = np.asarray(table, dtype=int)
    r, c = t.shape
    rows = np.repeat(np.arange(r), t.sum(axis=1))
    cols = np.concatenate([np.repeat(np.arange(c), t[i]) for i in range(r)])
    observed = chi2_statistic(t)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        shuffled = rng.permutation(cols)
        tab = np.zeros((r, c))
        np.add.at(tab, (rows, shuffled), 1)
        count += chi2_statistic(tab) >= observed - 1e-9
    return observed, float((count + 1) / (n_perm + 1))


def hypergeom_table_prob(a: int, b: int, c: int, d: int) -> float:
    """P(table [[a, b], [c, d]] | margins) = C(r1, a) C(r2, c) / C(n, c1)."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    return comb(r1, a) * comb(r2, c) / comb(n, c1)


def fisher_exact_2x2(table) -> float:
    """Two-sided Fisher exact p-value: sum the probabilities of all tables, with the same
    margins, that are no more likely than the observed one."""
    (a, b), (c, d) = np.asarray(table, dtype=int)
    r1, r2, c1 = a + b, c + d, a + c
    p_obs = hypergeom_table_prob(a, b, c, d)
    total = 0.0
    for a2 in range(max(0, c1 - r2), min(r1, c1) + 1):
        p = hypergeom_table_prob(a2, r1 - a2, c1 - a2, r2 - (c1 - a2))
        if p <= p_obs * (1 + 1e-7):
            total += p
    return min(total, 1.0)


def interior_digits(values) -> np.ndarray:
    """Digits strictly between the first and last digit of each integer value (needs >= 3 digits)."""
    out = []
    for v in np.asarray(values, dtype=int):
        s = str(abs(int(v)))
        out.extend(int(ch) for ch in s[1:-1])
    return np.array(out, dtype=int)


def digit_counts(digits) -> np.ndarray:
    """Counts of the digits 0..9."""
    return np.bincount(np.asarray(digits, dtype=int), minlength=10)

"""Simple random, stratified and weighted sampling designs (chapter 3.8 extension)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def simple_random_sample(df: pd.DataFrame, n: int, replace: bool = False, seed: int = 0) -> pd.DataFrame:
    """Draw n rows uniformly, without replacement by default."""
    idx = np.random.default_rng(seed).choice(len(df), size=n, replace=replace)
    return df.iloc[idx].reset_index(drop=True)


def stratified_sample(df: pd.DataFrame, strata: str, n_per: int | dict, seed: int = 0) -> pd.DataFrame:
    """Draw a simple random sample inside every stratum.

    `n_per` is one integer for all strata or a dict {level: n_h}. The result has
    a `design_weight` column N_h / n_h: how many population rows each sampled row stands for.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for level, grp in df.groupby(strata, sort=True):
        n_h = n_per[level] if isinstance(n_per, dict) else n_per
        idx = rng.choice(len(grp), size=n_h, replace=False)
        part = grp.iloc[idx].copy()
        part["design_weight"] = len(grp) / n_h
        parts.append(part)
    return pd.concat(parts).reset_index(drop=True)


def stratum_shares(df: pd.DataFrame, strata: str) -> dict:
    """Population proportions W_h = N_h / N."""
    return (df[strata].value_counts(normalize=True).sort_index()).to_dict()


def stratified_mean(sample: pd.DataFrame, weights: dict, value: str = "y", strata: str = "stratum") -> float:
    """Stratified estimator sum_h W_h * mean_h, with W_h the population shares."""
    means = sample.groupby(strata)[value].mean()
    return float(sum(weights[h] * means[h] for h in means.index))


def stratified_variance(sample: pd.DataFrame, weights: dict, value: str = "y", strata: str = "stratum") -> float:
    """Estimated variance of the stratified mean, sum_h W_h^2 s_h^2 / n_h (no finite-population correction)."""
    g = sample.groupby(strata)[value]
    var, n = g.var(ddof=1), g.size()
    return float(sum(weights[h] ** 2 * var[h] / n[h] for h in var.index))


def proportional_allocation(shares: dict, n_total: int) -> dict:
    """Sizes n_h = n * W_h (rounded, at least 1)."""
    return {h: max(1, int(round(n_total * w))) for h, w in shares.items()}

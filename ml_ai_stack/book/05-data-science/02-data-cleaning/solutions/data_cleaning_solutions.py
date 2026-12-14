"""Reference solutions for the chapter 5.2 exercises.

Exercise 1 (mechanisms).
(a) MCAR: interference is unrelated to the reading or to any other variable.
(b) MAR: missingness depends on age, which is observed for everyone. Imputing
    within age groups (or with a model using age) can remove the bias.
(c) MNAR: missingness depends on the unreported value itself.
(d) MAR, given the response date: missingness is explained by an observed variable
    (when the person answered). If early and late respondents differ, compare them
    before pooling.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from data_cleaning import is_missing_token


def parse_european_number(s: object) -> float | None:
    """'1.234,56' -> 1234.56: dots group thousands, the comma is the decimal mark."""
    if is_missing_token(s):
        return None
    text = str(s).strip().replace(".", "").replace(" ", "").replace(",", ".")
    if not re.fullmatch(r"-?\d+(\.\d+)?", text):
        return None
    return float(text)


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per column: real NaN count, count of missing-looking strings, and their total fraction."""
    nan = df.isna().sum()
    tokens = pd.Series({c: int(df[c].dropna().map(is_missing_token).sum()) for c in df.columns})
    return pd.DataFrame({"nan": nan, "tokens": tokens, "fraction": (nan + tokens) / len(df)})


def winsorize(x: np.ndarray, is_train: np.ndarray, lower: float = 0.01, upper: float = 0.99) -> np.ndarray:
    """Clip every value to the [lower, upper] quantiles of the training rows (NaN stays NaN)."""
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanquantile(x[is_train], [lower, upper])
    return np.clip(x, lo, hi)


def group_median_impute(values: np.ndarray, groups: np.ndarray, is_train: np.ndarray) -> np.ndarray:
    """Fill NaN with the training median of the row's group, else the overall training median."""
    v = pd.Series(np.asarray(values, dtype=float))
    g = pd.Series(np.asarray(groups))
    train = np.asarray(is_train)
    medians = v[train].groupby(g[train]).median()          # NaN values are skipped by median
    overall = float(np.nanmedian(v[train]))
    fill = g.map(medians).fillna(overall)
    return v.fillna(fill).to_numpy()


def simulate_mar(n: int = 20_000, seed: int = 0) -> dict[str, float]:
    """Income depends on plan; missingness depends only on plan. Compare imputed means with the truth."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(["basic", "pro"], n, p=[0.7, 0.3])
    income = np.where(plan == "pro", rng.normal(60_000, 5_000, n), rng.normal(30_000, 5_000, n))
    p_missing = np.where(plan == "pro", 0.5, 0.05)          # pro customers skip the question
    observed = np.where(rng.random(n) < p_missing, np.nan, income)
    is_train = np.ones(n, dtype=bool)
    overall = np.where(np.isnan(observed), np.nanmedian(observed), observed)
    grouped = group_median_impute(observed, plan, is_train)
    return {"true_mean": float(income.mean()), "overall_median_fill": float(overall.mean()),
            "group_median_fill": float(grouped.mean())}

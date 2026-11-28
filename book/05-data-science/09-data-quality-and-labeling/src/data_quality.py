"""Data validation, label-noise detection and annotator agreement, from scratch.

Validation: a `Check` is a named rule that marks each row OK or not; `validate`
runs checks and reports how many rows fail. `infer_schema` learns rules from a
trusted reference table so that later batches can be checked against it.

Labels: `cohen_kappa` and `fleiss_kappa` measure agreement beyond chance;
`confident_joint` and `find_label_issues` implement the confident-learning idea of
flagging examples whose given label disagrees with confident model predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Validation checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    """`ok(df)` returns a boolean Series: True where the row passes. `tolerance` is
    the largest fraction of failing rows that still counts as a pass."""
    name: str
    ok: Callable[[pd.DataFrame], pd.Series]
    tolerance: float = 0.0


def not_null(column: str, tolerance: float = 0.0) -> Check:
    return Check(f"{column} not null", lambda df: df[column].notna(), tolerance)


def unique(column: str) -> Check:
    return Check(f"{column} unique",
                 lambda df: ~(df[column].duplicated(keep=False) & df[column].notna()))


def in_range(column: str, lo: float, hi: float, tolerance: float = 0.0) -> Check:
    """Passes where the value is missing (use not_null for that) or lo <= value <= hi."""
    return Check(f"{column} in [{lo}, {hi}]",
                 lambda df: df[column].isna() | df[column].between(lo, hi), tolerance)


def in_set(column: str, allowed: set, tolerance: float = 0.0) -> Check:
    return Check(f"{column} in allowed set",
                 lambda df: df[column].isna() | df[column].isin(allowed), tolerance)


def matches(column: str, pattern: str, tolerance: float = 0.0) -> Check:
    return Check(f"{column} matches {pattern}",
                 lambda df: df[column].isna() | df[column].astype("string").str.fullmatch(pattern).fillna(False),
                 tolerance)


def references(column: str, valid_keys: pd.Series) -> Check:
    """Referential integrity: every non-null value must exist in `valid_keys`."""
    keys = set(valid_keys)
    return Check(f"{column} refers to an existing key", lambda df: df[column].isna() | df[column].isin(keys))


def rule(name: str, predicate: Callable[[pd.DataFrame], pd.Series], tolerance: float = 0.0) -> Check:
    """A business rule across columns, e.g. total == price * quantity."""
    return Check(name, predicate, tolerance)


def validate(df: pd.DataFrame, checks: list[Check]) -> pd.DataFrame:
    """One row per check: failing rows, failing fraction and pass/fail."""
    rows = []
    for c in checks:
        ok = c.ok(df).astype(bool)
        failed = int((~ok).sum())
        frac = failed / len(df) if len(df) else 0.0
        rows.append({"check": c.name, "failed_rows": failed, "fail_rate": round(frac, 4),
                     "passed": frac <= c.tolerance})
    return pd.DataFrame(rows)


def failing_rows(df: pd.DataFrame, check: Check) -> pd.DataFrame:
    return df[~check.ok(df).astype(bool)]


def infer_schema(df: pd.DataFrame, max_categories: int = 20, slack: float = 0.0) -> list[Check]:
    """Checks learned from a trusted reference table.

    Numeric column: not-null tolerance = observed null rate, range = observed min/max
    widened by `slack` of the range. Low-cardinality text column: the observed set of values.
    A unique column of integers or strings stays unique.
    """
    checks: list[Check] = []
    for col in df.columns:
        s = df[col]
        null_rate = float(s.isna().mean())
        checks.append(not_null(col, tolerance=null_rate))
        nonnull = s.dropna()
        if len(nonnull) == 0:
            continue
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            lo, hi = float(nonnull.min()), float(nonnull.max())
            pad = slack * (hi - lo)
            checks.append(in_range(col, lo - pad, hi + pad))
        elif nonnull.nunique() <= max_categories:
            checks.append(in_set(col, set(nonnull.unique())))
        if nonnull.is_unique and len(nonnull) > 1:
            checks.append(unique(col))
    return checks


# ---------------------------------------------------------------------------
# Inter-annotator agreement
# ---------------------------------------------------------------------------


def cohen_kappa(a, b, weights: str | None = None) -> float:
    """Cohen's kappa for two raters: (p_o - p_e) / (1 - p_e).

    p_o is the observed agreement, p_e the agreement expected if the two raters
    labelled independently with their own label frequencies. weights = "linear" or
    "quadratic" gives the weighted kappa for ordinal labels.
    """
    a, b = np.asarray(a), np.asarray(b)
    labels = np.unique(np.concatenate([a, b]))
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0))
    if weights is None:
        w = 1.0 - np.eye(k)
    else:
        d = np.abs(np.arange(k)[:, None] - np.arange(k)[None, :]).astype(float)
        w = d if weights == "linear" else d ** 2
    po_term, pe_term = (w * obs).sum(), (w * exp).sum()
    if pe_term == 0:                       # both raters used one single label: kappa is undefined
        return float("nan")
    return 1.0 - po_term / pe_term


def fleiss_kappa(counts: np.ndarray) -> float:
    """Fleiss' kappa. counts[i, j] = number of raters who gave item i the category j;
    every item must have the same number of raters."""
    counts = np.asarray(counts, dtype=float)
    n_items = counts.shape[0]
    n_raters = counts[0].sum()
    p_j = counts.sum(axis=0) / (n_items * n_raters)
    p_i = ((counts ** 2).sum(axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar, p_e = p_i.mean(), (p_j ** 2).sum()
    return float((p_bar - p_e) / (1 - p_e))


def ratings_to_counts(ratings: np.ndarray, n_categories: int) -> np.ndarray:
    """ratings[i, r] = category given to item i by rater r  ->  counts[i, j]."""
    ratings = np.asarray(ratings)
    return np.stack([(ratings == j).sum(axis=1) for j in range(n_categories)], axis=1)


def majority_vote(ratings: np.ndarray, n_categories: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Most common category per item; ties are broken at random."""
    rng = rng or np.random.default_rng(0)
    counts = ratings_to_counts(ratings, n_categories)
    out = np.empty(len(counts), dtype=int)
    for i, c in enumerate(counts):
        out[i] = rng.choice(np.flatnonzero(c == c.max()))
    return out


# ---------------------------------------------------------------------------
# Label noise
# ---------------------------------------------------------------------------


def flip_labels(y: np.ndarray, rate: float, n_classes: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric noise: each label is replaced, with probability `rate`, by a uniformly
    chosen *different* class. Returns (noisy labels, boolean mask of flipped items)."""
    y = np.asarray(y)
    flip = rng.random(len(y)) < rate
    shift = rng.integers(1, n_classes, size=len(y))
    noisy = np.where(flip, (y + shift) % n_classes, y)
    return noisy, flip


def confident_joint(pred_probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """C[i, j] = number of items with given label i that the model confidently believes belong to j.

    Per-class threshold t_j is the mean predicted probability of class j over the
    items labelled j. An item counts toward column j if p_j >= t_j; if several classes
    qualify, the one with the largest probability wins; items with no qualifying
    class are not counted (Northcutt et al. 2021).
    """
    n, k = pred_probs.shape
    t = np.array([pred_probs[labels == j, j].mean() for j in range(k)])
    C = np.zeros((k, k), dtype=int)
    for p, y in zip(pred_probs, labels):
        ok = np.flatnonzero(p >= t)
        if len(ok):
            C[y, ok[np.argmax(p[ok])]] += 1
    return C


def find_label_issues(pred_probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Boolean mask of items whose given label disagrees with the confident prediction."""
    n, k = pred_probs.shape
    t = np.array([pred_probs[labels == j, j].mean() for j in range(k)])
    flagged = np.zeros(n, dtype=bool)
    for i, (p, y) in enumerate(zip(pred_probs, labels)):
        ok = np.flatnonzero(p >= t)
        if len(ok):
            flagged[i] = ok[np.argmax(p[ok])] != y
    return flagged


# ---------------------------------------------------------------------------
# A synthetic customers/orders pair with injected faults (for the examples)
# ---------------------------------------------------------------------------

COUNTRY_CODES = ["DE", "ES", "FR", "IT", "PT"]


def make_tables(n_customers: int = 1000, n_orders: int = 3000, seed: int = 0,
                faulty: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Customers and orders. With faulty=True, known faults are injected and counted:
    duplicate customer ids, impossible ages, missing emails, bad country codes, orders
    pointing to customers that do not exist, and negative order amounts."""
    rng = np.random.default_rng(seed)
    customers = pd.DataFrame({
        "customer_id": np.arange(1, n_customers + 1),
        "age": rng.integers(18, 90, n_customers).astype(float),
        "country": rng.choice(COUNTRY_CODES, n_customers),
        "email": [f"user{i}@example.com" for i in range(1, n_customers + 1)],
    })
    orders = pd.DataFrame({
        "order_id": np.arange(1, n_orders + 1),
        "customer_id": rng.integers(1, n_customers + 1, n_orders),
        "amount": np.round(rng.lognormal(3.0, 0.7, n_orders), 2),
    })
    truth: dict = {}
    if faulty:
        dup = customers.sample(5, random_state=seed)               # exact copies of 5 clean rows
        customers = pd.concat([customers, dup], ignore_index=True)
        truth["duplicate_rows"] = 5 * 2                            # each duplicated id appears twice
        bad_age = rng.choice(n_customers, 12, replace=False)       # faults go into the original rows only
        customers.loc[bad_age[:6], "age"] = -1.0
        customers.loc[bad_age[6:], "age"] = 250.0
        truth["bad_age"] = 12
        customers.loc[rng.choice(n_customers, 40, replace=False), "email"] = None
        truth["missing_email"] = 40
        customers.loc[rng.choice(n_customers, 9, replace=False), "country"] = "DEU"
        truth["bad_country"] = 9
        orphan = rng.choice(n_orders, 25, replace=False)
        orders.loc[orphan, "customer_id"] = n_customers + 500 + np.arange(25)
        truth["orphan_orders"] = 25
        orders.loc[rng.choice(n_orders, 7, replace=False), "amount"] *= -1
        truth["negative_amount"] = 7
    return customers, orders, truth

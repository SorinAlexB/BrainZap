"""Helpers for the chapter 6.21 capstone: a synthetic customer-churn table, a
preprocessing pipeline, a cost-based threshold, slice metrics and a bootstrap
confidence interval.

The data are generated, so the truth is known: we can say which effects exist
and check that the model found them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure_months", "monthly_charge", "support_calls", "usage_hours", "age"]
ENGINEERED = ["monthly_excess_charge", "west_many_calls"]
CATEGORICAL = ["contract", "payment", "region"]
TARGET = "churned"


def make_churn_data(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Synthetic subscription customers. Churn depends on contract type, tenure,
    support calls and an interaction between charge and contract; usage_hours has
    about 10% missing values (more for new customers); age is pure noise."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(["monthly", "yearly", "two_year"], n, p=[0.55, 0.25, 0.20])
    payment = rng.choice(["card", "transfer", "cheque"], n, p=[0.5, 0.3, 0.2])
    region = rng.choice(["north", "south", "east", "west"], n, p=[0.3, 0.3, 0.25, 0.15])
    tenure = np.minimum(rng.exponential(24, n), 72).round(0)
    charge = (30 + 0.8 * rng.normal(size=n) * 10 + 15 * (contract == "monthly")).clip(10, 150).round(2)
    calls = rng.poisson(0.5 + 0.04 * (charge - 30).clip(0) + 0.5 * (payment == "cheque"))
    usage = (100 + 0.5 * charge + rng.normal(0, 25, n)).clip(0).round(1)
    age = rng.integers(18, 80, n).astype(float)

    logit = (-1.0
             + 1.2 * (contract == "monthly") - 1.0 * (contract == "two_year")
             - 0.035 * tenure
             + 0.35 * calls
             + 0.02 * (charge - 45) * (contract == "monthly")
             + 0.6 * (payment == "cheque")
             + 1.2 * (region == "west") * (calls >= 2))       # a harder subgroup
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))

    miss = rng.random(n) < 0.06 + 0.10 * (tenure < 6)
    usage = np.where(miss, np.nan, usage)
    return pd.DataFrame({"tenure_months": tenure, "monthly_charge": charge, "support_calls": calls.astype(float),
                         "usage_hours": usage, "age": age, "contract": contract, "payment": payment,
                         "region": region, TARGET: churn.astype(int)})


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise engineered features (no fitting, so no leakage): the part of the charge above 45
    for month-to-month customers, and an indicator for 2+ support calls in the west region."""
    out = df.copy()
    out["monthly_excess_charge"] = (out["contract"] == "monthly") * (out["monthly_charge"] - 45)
    out["west_many_calls"] = ((out["region"] == "west") & (out["support_calls"] >= 2)).astype(float)
    return out


def make_preprocessor(scale: bool = True, numeric: list[str] | None = None) -> ColumnTransformer:
    """Median-impute and scale the numeric columns; impute (most frequent) and one-hot the categorical ones.
    Fitted inside a Pipeline, so that during cross-validation it only ever sees training folds."""
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC if numeric is None else numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])


def expected_cost(y_true: np.ndarray, y_pred: np.ndarray, cost_fn: float = 3.0, cost_fp: float = 1.0) -> float:
    """Average cost per customer: a missed churner (false negative) costs `cost_fn`, a wasted
    retention offer (false positive) costs `cost_fp`."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return float((cost_fn * fn + cost_fp * fp) / len(y_true))


def best_threshold(y_true: np.ndarray, scores: np.ndarray, cost_fn: float = 3.0,
                   cost_fp: float = 1.0) -> tuple[float, float]:
    """Threshold on the score that minimizes the expected cost (ties: the larger one).
    Returns (threshold, cost). Predicts 1 when score >= threshold."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    candidates = np.unique(scores)
    best_t, best_c = float(candidates[0]), np.inf
    for t in candidates:
        c = expected_cost(y_true, (scores >= t).astype(int), cost_fn, cost_fp)
        if c <= best_c:
            best_t, best_c = float(t), c
    return best_t, best_c


def slice_report(df: pd.DataFrame, y_true: np.ndarray, scores: np.ndarray, column: str,
                 threshold: float) -> pd.DataFrame:
    """Per-group size, churn rate, mean predicted score, recall and precision at `threshold`."""
    d = pd.DataFrame({"g": df[column].to_numpy(), "y": np.asarray(y_true), "s": np.asarray(scores)})
    d["pred"] = (d["s"] >= threshold).astype(int)
    rows = []
    for g, part in d.groupby("g"):
        tp = int(((part.pred == 1) & (part.y == 1)).sum())
        rows.append({"group": g, "n": len(part), "churn_rate": part.y.mean(), "mean_score": part.s.mean(),
                     "recall": tp / max(int((part.y == 1).sum()), 1),
                     "precision": tp / max(int((part.pred == 1).sum()), 1)})
    return pd.DataFrame(rows).set_index("group")


def bootstrap_ci(metric, y_true: np.ndarray, scores: np.ndarray, n_boot: int = 500, level: float = 0.95,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for metric(y_true, scores), resampling test rows."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        vals.append(metric(y_true[idx], scores[idx]))
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)

"""Bridged Schema: use old data whose category set has changed (chapter 15.21)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

NEW_CATS = ["cash", "gift", "debit", "credit"]
OLD_CATS = ["cash", "card"]
TIP_EFFECT = {"cash": -0.04, "gift": 0.0, "debit": 0.02, "credit": 0.06}


def make_trips(n: int, regime: str, seed: int) -> pd.DataFrame:
    """Synthetic taxi-like rows with a fare and a payment type; the target is the tip share of the fare.

    regime "new": payment in {cash, gift, debit, credit} with shares 0.3, 0.1, 0.25, 0.35.
    regime "old": the same people, but debit and credit were recorded as one value, "card"
    (gift cards did not exist; the share of cash is 0.45).
    """
    rng = np.random.default_rng(seed)
    fare = rng.uniform(5, 60, n)
    if regime == "new":
        pay = rng.choice(NEW_CATS, n, p=[0.3, 0.1, 0.25, 0.35])
    else:
        pay = rng.choice(["cash", "debit", "credit"], n, p=[0.45, 0.2, 0.35])
    tip = 0.08 + 0.001 * fare + np.vectorize(TIP_EFFECT.get)(pay) + rng.normal(0, 0.01, n)
    df = pd.DataFrame({"fare": fare, "payment": pay, "tip": tip})
    if regime == "old":
        df["payment"] = df["payment"].replace({"debit": "card", "credit": "card"})
    return df


def static_bridge_vector(new_payments: pd.Series, old_value: str = "card") -> np.ndarray:
    """Vector over NEW_CATS for an old 'card': the share of each new category among the new values that
    'card' could mean (debit and credit), taken from the new data's own frequencies."""
    counts = new_payments.value_counts()
    v = np.array([counts.get(c, 0) if c in ("debit", "credit") else 0 for c in NEW_CATS], dtype=float)
    return v / v.sum()


def to_matrix_static(df: pd.DataFrame, bridge: np.ndarray) -> np.ndarray:
    """Features [fare, one column per NEW_CATS]: old 'cash' is one-hot, old 'card' is the static bridging vector."""
    cols = []
    for p in df["payment"]:
        if p in NEW_CATS:
            cols.append(np.eye(len(NEW_CATS))[NEW_CATS.index(p)])
        elif p == "card":
            cols.append(bridge)
        else:
            raise ValueError(p)
    return np.c_[df["fare"].to_numpy(), np.array(cols)]


def to_matrix_probabilistic(df: pd.DataFrame, bridge: np.ndarray, seed: int = 0) -> np.ndarray:
    """Like the static version, but each old 'card' row is assigned ONE new category at random, drawn from `bridge`."""
    rng = np.random.default_rng(seed)
    cols = []
    for p in df["payment"]:
        if p == "card":
            cols.append(np.eye(len(NEW_CATS))[rng.choice(len(NEW_CATS), p=bridge)])
        else:
            cols.append(np.eye(len(NEW_CATS))[NEW_CATS.index(p)])
    return np.c_[df["fare"].to_numpy(), np.array(cols)]


def to_matrix_union(df: pd.DataFrame) -> np.ndarray:
    """Union schema: fare plus one column for every category ever seen (cash, card, gift, debit, credit)."""
    cats = ["cash", "card", "gift", "debit", "credit"]
    return np.c_[df["fare"].to_numpy(), np.array([np.eye(len(cats))[cats.index(p)] for p in df["payment"]])]


def fit_linear(x: np.ndarray, y: np.ndarray) -> LinearRegression:
    """Least squares on [fare, payment columns]. Linear, so a fractional column means 'part debit, part credit'."""
    return LinearRegression().fit(x, y)


def rmse(model, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((model.predict(x) - y) ** 2)))


def eval_sd_by_size(errors: np.ndarray, sizes: list[int], repeats: int = 25, seed: int = 0) -> dict[int, float]:
    """For each size m, draw `repeats` random subsets of m rows of the squared errors and return the standard
    deviation of the resulting RMSE: how much the metric moves just from which rows are in the evaluation set."""
    rng = np.random.default_rng(seed)
    out = {}
    for m in sizes:
        vals = [np.sqrt(errors[rng.choice(len(errors), m, replace=False)].mean()) for _ in range(repeats)]
        out[m] = float(np.std(vals))
    return out

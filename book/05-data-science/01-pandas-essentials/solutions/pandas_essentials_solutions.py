"""Reference solutions for the chapter 5.1 exercises.

Exercise 1 (alignment). Labels are matched, not positions. Index 0 exists only on
the left and index 3 only on the right, so the result is
{0: NaN, 1: 2 + 1 = 3.0, 2: 3 + 2 = 5.0, 3: NaN}, with float64 dtype because NaN
is a float. For the positional sum, drop the labels on one side:
`a + b.to_numpy()` or `a.reset_index(drop=True) + b.reset_index(drop=True)`,
which gives [2, 4, 6].
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd


def product_summary(orders: pd.DataFrame) -> pd.DataFrame:
    """Mean quantity per order and number of distinct customers, per product."""
    return orders.groupby("product").agg(mean_quantity=("quantity", "mean"),
                                         customers=("customer_id", "nunique"))


def revenue_share_by_city(orders: pd.DataFrame, customers: pd.DataFrame) -> pd.Series:
    """Share of total revenue per city; orders with an unknown customer go to 'unknown'."""
    joined = orders.merge(customers[["customer_id", "city"]], on="customer_id",
                          how="left", validate="many_to_one")
    revenue = joined["quantity"] * joined["unit_price"]
    by_city = revenue.groupby(joined["city"].fillna("unknown")).sum()
    return by_city / by_city.sum()


def outer_join(left: list[dict], right: list[dict], on: str) -> list[dict]:
    """Full outer hash join of two lists of dicts on one key (no column-name clashes assumed)."""
    index: dict[object, list[dict]] = defaultdict(list)
    for r in right:
        index[r[on]].append(r)
    left_cols = [c for c in (left[0] if left else {}) if c != on]
    right_cols = [c for c in (right[0] if right else {}) if c != on]
    out, matched = [], set()
    for l in left:
        partners = index.get(l[on], [])
        if partners:
            matched.add(l[on])
        for m in partners or [None]:
            row = {on: l[on], **{c: l[c] for c in left_cols}}
            row.update({c: (None if m is None else m[c]) for c in right_cols})
            out.append(row)
    for r in right:
        if r[on] not in matched:
            out.append({on: r[on], **{c: None for c in left_cols}, **{c: r[c] for c in right_cols}})
    return out


def prior_spend(orders: pd.DataFrame) -> pd.DataFrame:
    """Add `prior_spend`: the customer's revenue from strictly earlier orders (0 for the first)."""
    out = orders.sort_values(["date", "order_id"]).copy()
    revenue = out["quantity"] * out["unit_price"]
    # Running total including this order, minus this order = total of earlier orders.
    out["prior_spend"] = (revenue.groupby(out["customer_id"]).cumsum() - revenue).round(2)
    return out.sort_index()

"""A tiny shop database plus relational operations in pure Python, for chapter 1.8.

A table is a list of dicts (one dict per row). The functions mirror SQL
clauses so their results can be checked against SQLite.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from typing import Any, Callable, Iterable

Row = dict[str, Any]

CUSTOMERS = [
    # (id, name, country, signup_date)
    (1, "Ana", "PT", "2024-01-05"),
    (2, "Ben", "UK", "2024-01-20"),
    (3, "Chen", "CN", "2024-02-11"),
    (4, "Dara", "UK", "2024-03-02"),
    (5, "Eli", None, "2024-03-15"),        # country unknown: NULL
    (6, "Fay", "PT", "2024-04-01"),        # never ordered
]

ORDERS = [
    # (id, customer_id, order_date, amount)
    (101, 1, "2024-01-10", 30.0),
    (102, 1, "2024-02-03", 45.5),
    (103, 2, "2024-02-14", 12.0),
    (104, 3, "2024-02-20", 80.0),
    (105, 1, "2024-03-01", 22.5),
    (106, 4, "2024-03-05", 60.0),
    (107, 2, "2024-03-09", 18.0),
    (108, 3, "2024-03-22", 95.0),
    (109, 5, "2024-03-25", 40.0),
    (110, 4, "2024-04-02", None),         # amount not yet known: NULL
    (111, 3, "2024-04-10", 15.0),
    (112, 1, "2024-04-18", 51.0),
]


def make_shop_db() -> sqlite3.Connection:
    """An in-memory SQLite database with `customers` and `orders` tables."""
    con = sqlite3.connect(":memory:")
    con.executescript("""
        CREATE TABLE customers (
            id          INTEGER PRIMARY KEY,
            name        TEXT NOT NULL,
            country     TEXT,
            signup_date TEXT NOT NULL
        );
        CREATE TABLE orders (
            id          INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id),
            order_date  TEXT NOT NULL,
            amount      REAL
        );
    """)
    con.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", CUSTOMERS)
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", ORDERS)
    con.commit()
    return con


def as_rows(columns: list[str], tuples: Iterable[tuple]) -> list[Row]:
    """Turn tuples into dict rows with the given column names."""
    return [dict(zip(columns, t)) for t in tuples]


def where(rows: list[Row], predicate: Callable[[Row], bool]) -> list[Row]:
    """SQL WHERE: keep rows for which the predicate is true."""
    return [r for r in rows if predicate(r)]


def select(rows: list[Row], columns: list[str]) -> list[Row]:
    """SQL SELECT col1, col2 (projection)."""
    return [{c: r[c] for c in columns} for r in rows]


def inner_join(left: list[Row], right: list[Row], left_key: str, right_key: str,
               right_prefix: str = "r_") -> list[Row]:
    """Hash join: build a dict on the right table, probe it with each left row.

    O(len(left) + len(right) + output size). Right-hand columns are renamed with
    `right_prefix` so names do not clash. NULL keys never match, as in SQL.
    """
    index: dict[Any, list[Row]] = defaultdict(list)
    for r in right:
        if r[right_key] is not None:
            index[r[right_key]].append(r)
    out = []
    for l in left:
        for r in index.get(l[left_key], []):
            out.append({**l, **{right_prefix + k: v for k, v in r.items()}})
    return out


def left_join(left: list[Row], right: list[Row], left_key: str, right_key: str,
              right_prefix: str = "r_", right_columns: list[str] | None = None) -> list[Row]:
    """Like inner_join, but a left row with no match is kept once, with right columns None.

    The right-hand column names come from `right_columns`, or from the first right row.
    With an empty right table you must pass `right_columns` (SQL still returns
    those columns, filled with NULL); otherwise a ValueError is raised.
    """
    index: dict[Any, list[Row]] = defaultdict(list)
    for r in right:
        if r[right_key] is not None:
            index[r[right_key]].append(r)
    if right_columns is None:
        if not right:
            raise ValueError("right table is empty: pass right_columns")
        right_columns = list(right[0])
    right_cols = right_columns
    out = []
    for l in left:
        matches = index.get(l[left_key], [])
        if matches:
            for r in matches:
                out.append({**l, **{right_prefix + k: v for k, v in r.items()}})
        else:
            out.append({**l, **{right_prefix + k: None for k in right_cols}})
    return out


def group_by(rows: list[Row], key: str, aggregates: dict[str, tuple[str, str]]) -> list[Row]:
    """SQL GROUP BY key with aggregates {out_name: (function, column)}.

    function is one of "count", "count_star", "sum", "avg", "max", "min".
    Like SQL, every function except count_star ignores NULLs (None), and
    sum/avg/max/min of only NULLs is NULL. Groups come out sorted by key,
    with a NULL key first (SQLite's order for NULL).
    """
    groups: dict[Any, list[Row]] = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    out = []
    for k in sorted(groups, key=lambda v: (v is not None, v)):
        g = groups[k]
        row: Row = {key: k}
        for name, (fn, col) in aggregates.items():
            values = [r[col] for r in g if r[col] is not None] if fn != "count_star" else g
            if fn in ("count", "count_star"):
                row[name] = len(values)
            elif not values:
                row[name] = None
            elif fn == "sum":
                row[name] = sum(values)
            elif fn == "avg":
                row[name] = sum(values) / len(values)
            elif fn == "max":
                row[name] = max(values)
            elif fn == "min":
                row[name] = min(values)
            else:
                raise ValueError(f"unknown aggregate {fn}")
        out.append(row)
    return out

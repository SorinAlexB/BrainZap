"""Solutions for chapter 15.18 exercises."""
from __future__ import annotations

import numpy as np

from analytics_storage import rle_runs, sort_columns


def add_weekend_query(con) -> list[tuple]:
    """Exercise 1: units per category on weekends, using the is_weekend flag already in dim_date."""
    rows = con.execute("""SELECT p.category, SUM(f.qty) FROM fact_sales f JOIN dim_date d USING (date_key)
                          JOIN dim_product p USING (product_key) WHERE d.is_weekend GROUP BY 1 ORDER BY 1""").fetchall()
    return [(c, int(u)) for c, u in rows]


def add_region_dimension(con) -> None:
    """Exercise 1 (second part): a customer-region view joined through dim_customer, with no change to fact_sales."""
    con.execute("CREATE OR REPLACE VIEW revenue_by_customer_region AS "
                "SELECT c.region, SUM(f.net_price) AS revenue FROM fact_sales f JOIN dim_customer c USING (customer_key) GROUP BY 1")


def scd2_apply(history: list[dict], key: int, new_attrs: dict, effective: int) -> list[dict]:
    """Exercise 2: a type-2 slowly changing dimension. Close the current row (valid_to = effective) and append a new
    current row. `history` rows have key, attrs, valid_from, valid_to (None while current)."""
    out = [dict(r) for r in history]
    for r in out:
        if r["key"] == key and r["valid_to"] is None:
            r["valid_to"] = effective
    out.append({"key": key, "attrs": dict(new_attrs), "valid_from": effective, "valid_to": None})
    return out


def scd2_as_of(history: list[dict], key: int, when: int) -> dict | None:
    for r in history:
        if r["key"] == key and r["valid_from"] <= when and (r["valid_to"] is None or when < r["valid_to"]):
            return r["attrs"]
    return None


def cube_cells(dim_sizes: list[int], rollups: bool = False) -> int:
    """Exercise 3: cells of a cube over dimensions of the given sizes. With roll-ups stored too (every subset of
    dimensions aggregated), each dimension has one extra 'all' value."""
    n = 1
    for s in dim_sizes:
        n *= (s + 1) if rollups else s
    return n


def best_sort_key(columns: dict[str, np.ndarray], candidates: list[list[str]]) -> tuple[list[str], int]:
    """Exercise 4: among candidate sort keys, the one that minimises total runs summed over all columns."""
    best = None
    for keys in candidates:
        total = sum(rle_runs(c) for c in sort_columns(columns, keys).values())
        if best is None or total < best[1]:
            best = (keys, total)
    return best

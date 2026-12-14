"""Chapter 5.1: the core table operations of pandas, written with plain Python.

A table is a list of rows, each row a dict from column name to value. These
functions are slow and simple on purpose: they show what pandas does for you.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

Row = dict[str, object]


def _convert(text: str) -> object:
    """Turn one CSV field into int, float, or str (empty string -> None)."""
    if text == "":
        return None
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read_csv_rows(path: str | Path) -> list[Row]:
    """Read a CSV file with a header row into a list of dicts, guessing int/float/str per field."""
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: _convert(v) for k, v in row.items()} for row in csv.DictReader(f)]


def select(rows: Iterable[Row], where: Callable[[Row], bool], columns: list[str] | None = None) -> list[Row]:
    """Keep rows where `where(row)` is true, and optionally only some columns."""
    out = []
    for r in rows:
        if where(r):
            out.append({c: r[c] for c in columns} if columns else dict(r))
    return out


def group_aggregate(rows: Iterable[Row], by: str, column: str,
                    func: Callable[[list], object]) -> dict[object, object]:
    """Split rows by the value of `by`, apply `func` to each group's `column` values, combine into a dict.

    Groups appear in sorted key order, like pandas' default `groupby(sort=True)`.
    Rows whose key is None are dropped, like pandas' default `dropna=True`.
    """
    groups: dict[object, list] = defaultdict(list)
    for r in rows:
        key = r[by]
        if key is not None:
            groups[key].append(r[column])
    return {k: func(groups[k]) for k in sorted(groups)}


def hash_join(left: list[Row], right: list[Row], on: str, how: str = "inner") -> list[Row]:
    """Join two tables on one key column with a hash table: O(len(left) + len(right) + output).

    how="inner" keeps matching pairs; how="left" also keeps unmatched left rows,
    filling the right-hand columns with None. Overlapping non-key columns get
    suffixes "_x" (left) and "_y" (right), as in pandas.
    """
    if how not in ("inner", "left"):
        raise ValueError("how must be 'inner' or 'left'")
    index: dict[object, list[Row]] = defaultdict(list)
    for r in right:                                    # build phase: hash the right table
        index[r[on]].append(r)
    left_cols = list(left[0]) if left else []
    right_cols = [c for c in (right[0] if right else {}) if c != on]
    clash = set(left_cols) & set(right_cols)

    def name(col: str, side: str) -> str:
        return f"{col}_{side}" if col in clash else col

    out = []
    for l in left:                                     # probe phase: look up each left row
        matches = index.get(l[on], [])
        if not matches and how == "left":
            matches = [None]
        for m in matches:
            row = {name(c, "x") if c != on else c: l[c] for c in left_cols}
            for c in right_cols:
                row[name(c, "y")] = None if m is None else m[c]
            out.append(row)
    return out


def melt_rows(rows: Iterable[Row], id_col: str, value_cols: list[str],
              var_name: str = "variable", value_name: str = "value") -> list[Row]:
    """Wide to long: one output row per (input row, value column)."""
    out = []
    for c in value_cols:                               # pandas' melt order: column by column
        for r in rows:
            out.append({id_col: r[id_col], var_name: c, value_name: r[c]})
    return out


def align_add(a: dict[object, float], b: dict[object, float]) -> dict[object, float | None]:
    """Add two label->value maps the way pandas adds two Series: match labels, None where one is missing."""
    labels = sorted(set(a) | set(b))
    return {k: a[k] + b[k] if k in a and k in b else None for k in labels}

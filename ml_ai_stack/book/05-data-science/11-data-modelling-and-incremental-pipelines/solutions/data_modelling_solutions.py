"""Reference solutions for the chapter 5.11 exercises."""
from __future__ import annotations

import pandas as pd

from data_modelling import SnapshotTable


def scd1_apply(dim: pd.DataFrame | None, snapshot: pd.DataFrame, key: str) -> pd.DataFrame:
    """Type-1 dimension: overwrite attributes in place, no history."""
    return snapshot.copy().sort_values(key).reset_index(drop=True)


def versions_on(dim: pd.DataFrame, key: str, day: int) -> pd.DataFrame:
    """The dimension as it was on `day`: every row valid on that day."""
    return dim[(dim.valid_from <= day) & (day < dim.valid_to)].sort_values(key).reset_index(drop=True)


def max_delay_lookback(orders: pd.DataFrame, quantile: float = 1.0) -> int:
    """The lookback (in days) that covers the given quantile of arrival delays."""
    return int((orders.arrival_day - orders.event_day).quantile(quantile))


def dedupe_latest(df: pd.DataFrame, key: str, order_col: str) -> pd.DataFrame:
    """Keep the latest row per key by order_col (the 'deduplicate before MERGE' step)."""
    return df.sort_values(order_col).drop_duplicates(key, keep="last").sort_values(key).reset_index(drop=True)


def compact(table: SnapshotTable) -> int:
    """Rewrite the current version's files into a single file (compaction of small files), as a new version."""
    cur = table.versions[-1]
    df = table.read()
    return table.commit(add=[df], remove=cur)


def vacuum(table: SnapshotTable, keep_versions: int) -> int:
    """Delete files not referenced by the last `keep_versions` versions; returns how many were removed.
    Time travel to older versions stops working."""
    live = {f for v in table.versions[-keep_versions:] for f in v}
    dead = [f for f in table.files if f not in live]
    for f in dead:
        del table.files[f]
    return len(dead)

"""Solutions for chapter 15.19 exercises."""
from __future__ import annotations

import random
import sqlite3

from dataflow_correctness import FeatureView, merkle_levels, make_spend_events, run_schedule


def ramp_is_monotone(percents: list[int], n_users: int = 200) -> bool:
    """Exercise 1: as the percentage rises, the set of users on the new view only grows, so nobody flips back and forth."""
    from dataflow_correctness import route_to_new
    prev: set[int] = set()
    for p in sorted(percents):
        cur = {u for u in range(n_users) if route_to_new(u, p)}
        if not prev <= cur:
            return False
        prev = cur
    return True


def lag_when_stale_view_replayed(seed: int = 0) -> tuple[int, bool]:
    """Exercise 2: a view that stops consuming for a while, then catches up. Returns (events it was behind, equals the
    always-current view after catch-up)."""
    log = make_spend_events(300, seed)
    current, lagging = FeatureView(7), FeatureView(7)
    current.catch_up(log)
    lagging.catch_up(log[:100])
    behind = len(log) - lagging.offset
    lagging.catch_up(log)
    today = log[-1][0]
    return behind, all(current.value(u, today) == lagging.value(u, today) for u in range(20))


def idempotent_credit(db: sqlite3.Connection, request_id: int, account: int, amount: int) -> bool:
    """Exercise 3: apply a credit once per request id inside one transaction. Returns True if it was applied now."""
    try:
        with db:
            db.execute("INSERT INTO applied(request_id) VALUES (?)", (request_id,))
            db.execute("UPDATE balances SET amount = amount + ? WHERE account = ?", (amount, account))
        return True
    except sqlite3.IntegrityError:
        return False


def crash_safe_fraction(n_seeds: int = 50, crash_p: float = 0.3) -> float:
    """Exercise 3 (follow-up): share of crash schedules that end exactly right even at a high crash rate."""
    return sum(run_schedule(s, crash_p=crash_p)["exact"] for s in range(n_seeds)) / n_seeds


def merkle_comparisons_by_size(sizes: list[int]) -> list[tuple[int, int, int]]:
    """Exercise 4: for each table size, (rows, tree height, hash comparisons to find one corrupted row at the last index)."""
    from dataflow_correctness import find_difference
    out = []
    for n in sizes:
        rows = [f"r{i}".encode() for i in range(n)]
        a = merkle_levels(rows)
        rows2 = list(rows)
        rows2[-1] = b"corrupted"
        b = merkle_levels(rows2)
        idx, comps = find_difference(a, b)
        assert idx == n - 1
        out.append((n, len(a) - 1, comps))
    return out

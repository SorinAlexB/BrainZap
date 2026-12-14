"""Retention and k-anonymity for chapter 16.3: delete or aggregate old events in
SQLite, generalise a released table until every group of quasi-identifiers has
at least k rows, and run a linkage attack before and after."""
from __future__ import annotations

import sqlite3
from collections import Counter

import numpy as np

QI = ["zip", "age", "sex"]


def make_event_db(n_events: int = 5000, days: int = 365, seed: int = 0) -> sqlite3.Connection:
    """Synthetic clickstream: (id, user, day, page). Day 0 is the oldest, day `days - 1` today."""
    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, user INTEGER, day INTEGER, page TEXT)")
    conn.execute("CREATE TABLE daily_counts (day INTEGER, page TEXT, n INTEGER, PRIMARY KEY (day, page))")
    pages = ["home", "search", "item", "cart"]
    conn.executemany("INSERT INTO events (user, day, page) VALUES (?, ?, ?)",
                     [(int(rng.integers(0, 500)), int(rng.integers(0, days)), pages[int(rng.integers(0, 4))])
                      for _ in range(n_events)])
    conn.commit()
    return conn


def apply_retention(conn: sqlite3.Connection, today: int, keep_days: int) -> dict[str, int]:
    """Keep per-user events for `keep_days` days. Older events are first rolled up into
    anonymous daily page counts (no user id) and then deleted, in one transaction."""
    cutoff = today - keep_days
    with conn:
        old = conn.execute("SELECT COUNT(*) FROM events WHERE day < ?", (cutoff,)).fetchone()[0]
        conn.execute("""INSERT INTO daily_counts (day, page, n)
                        SELECT day, page, COUNT(*) FROM events WHERE day < ? GROUP BY day, page
                        ON CONFLICT (day, page) DO UPDATE SET n = n + excluded.n""", (cutoff,))
        conn.execute("DELETE FROM events WHERE day < ?", (cutoff,))
    return {"deleted": old, "kept": conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]}


def make_people(n: int = 1500, seed: int = 0) -> list[dict]:
    """Synthetic people with quasi-identifiers and a sensitive value."""
    rng = np.random.default_rng(seed)
    return [{"id": i, "zip": f"{int(rng.integers(10000, 10040)):05d}", "age": int(rng.integers(18, 80)),
             "sex": "MF"[int(rng.integers(0, 2))], "diagnosis": int(rng.integers(0, 5))} for i in range(n)]


def k_of(rows: list[dict], qi: list[str] = QI) -> int:
    """The smallest group size over combinations of quasi-identifier values (the table's k)."""
    return min(Counter(tuple(r[c] for c in qi) for r in rows).values())


def generalise(rows: list[dict], zip_digits: int, age_band: int) -> list[dict]:
    """Coarsen quasi-identifiers: keep a ZIP prefix and replace age by the start of its band."""
    return [{**r, "zip": r["zip"][:zip_digits], "age": 18 + (r["age"] - 18) // age_band * age_band} for r in rows]


def generalise_until_k(rows: list[dict], k: int) -> tuple[list[dict], tuple[int, int]]:
    """Try ever coarser settings (shorter ZIP prefix, wider age band) until the table is k-anonymous."""
    for zip_digits, band in [(5, 1), (5, 5), (4, 5), (4, 10), (3, 10), (3, 20), (2, 20), (0, 70)]:
        out = generalise(rows, zip_digits, band)
        if k_of(out) >= k:
            return out, (zip_digits, band)
    raise ValueError("cannot reach that k")


def linkage_attack(released: list[dict], public: list[dict], qi: list[str] = QI) -> dict[str, int]:
    """The attacker holds a public list (name = id, plus the quasi-identifiers) and matches it to the
    released table, which has no ids. A released row is re-identified when exactly one public record
    shares its quasi-identifiers. We know the truth (released rows keep a hidden `id`) so we can say how many
    of those matches were right."""
    index: dict[tuple, list[int]] = {}
    for p in public:
        index.setdefault(tuple(p[c] for c in qi), []).append(p["id"])
    unique = correct = 0
    for r in released:
        cands = index.get(tuple(r[c] for c in qi), [])
        if len(cands) == 1:
            unique += 1
            correct += cands[0] == r["id"]
    return {"released": len(released), "re_identified": unique, "correct": correct}

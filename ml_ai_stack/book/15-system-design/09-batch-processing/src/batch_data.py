"""Small synthetic datasets for the batch-processing chapter (seeded, no files)."""
from __future__ import annotations

import random

URLS = ["/home", "/search", "/item/1", "/item/2", "/item/3", "/cart", "/checkout", "/help", "/login", "/about"]
COUNTRIES = ["DE", "FR", "IN", "US", "BR"]


def make_users(n_users: int, seed: int = 0) -> list[tuple[int, str]]:
    """(user_id, country) rows."""
    rng = random.Random(seed)
    return [(u, rng.choice(COUNTRIES)) for u in range(n_users)]


def make_events(n_events: int, n_users: int, hot_share: float = 0.0, seed: int = 1) -> list[tuple[int, int, str]]:
    """(event_id, user_id, url) rows. User 0 gets `hot_share` of all events, the rest are uniform.

    A few events belong to user ids that are not in the users table (n_users + 5),
    like real logs with unknown users.
    """
    rng = random.Random(seed)
    events = []
    for e in range(n_events):
        if rng.random() < hot_share:
            u = 0
        elif rng.random() < 0.01:
            u = n_users + 5
        else:
            u = rng.randrange(n_users)
        events.append((e, u, rng.choice(URLS) if rng.random() < 0.5 else URLS[min(int(rng.expovariate(0.6)), len(URLS) - 1)]))
    return events


def log_lines(events: list[tuple[int, int, str]]) -> list[str]:
    """Render events as web server log lines: 'user_id url status'."""
    return [f"{u} {url} {200 if e % 17 else 500}" for e, u, url in events]


def split(records: list, n_splits: int) -> list[list]:
    """Cut a list into n_splits roughly equal contiguous input splits."""
    size = -(-len(records) // n_splits)
    return [records[i:i + size] for i in range(0, len(records), size)] if records else [[]]

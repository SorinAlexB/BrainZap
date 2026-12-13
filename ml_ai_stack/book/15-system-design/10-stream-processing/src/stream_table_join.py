"""Stream-table join: enrich click events with the user's current country.

The table is a changelog stream of (user, country) updates. Two ways to join:

* `join_in_arrival_order`: keep a local copy of the table, update it as changelog
  records arrive, look up each click when it arrives. The result depends on the
  race between the two streams.
* `join_as_of_event_time`: keep every version of each row with its validity time
  and look up the version valid at the click's *event* time. The result does not
  depend on arrival order (as long as the history is kept and the lookup waits
  until the table stream has caught up).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass


@dataclass(frozen=True)
class Click:
    id: int
    user: str
    event_time: float


@dataclass(frozen=True)
class ProfileUpdate:
    user: str
    country: str
    event_time: float


def join_in_arrival_order(items: list) -> dict[int, str | None]:
    """items: clicks and profile updates in the order they arrive. Returns click id -> country seen at lookup time."""
    table: dict[str, str] = {}
    out: dict[int, str | None] = {}
    for it in items:
        if isinstance(it, ProfileUpdate):
            table[it.user] = it.country
        else:
            out[it.id] = table.get(it.user)
    return out


class VersionedTable:
    """All versions of each row, so that lookups can ask 'what was the value at time t?'."""
    def __init__(self) -> None:
        self.times: dict[str, list[float]] = {}
        self.values: dict[str, list[str]] = {}

    def put(self, user: str, country: str, event_time: float) -> None:
        ts = self.times.setdefault(user, [])
        vs = self.values.setdefault(user, [])
        i = bisect.bisect_right(ts, event_time)
        ts.insert(i, event_time)
        vs.insert(i, country)

    def as_of(self, user: str, t: float) -> str | None:
        ts = self.times.get(user, [])
        i = bisect.bisect_right(ts, t)
        return self.values[user][i - 1] if i else None


def join_as_of_event_time(items: list) -> dict[int, str | None]:
    """Buffer clicks until the end (stand-in for 'wait for the watermark'), then look up as of event time."""
    table = VersionedTable()
    clicks = []
    for it in items:
        if isinstance(it, ProfileUpdate):
            table.put(it.user, it.country, it.event_time)
        else:
            clicks.append(it)
    return {c.id: table.as_of(c.user, c.event_time) for c in clicks}

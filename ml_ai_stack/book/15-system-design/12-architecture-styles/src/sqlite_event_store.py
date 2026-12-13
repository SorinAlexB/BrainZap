"""The same event store on SQLite: an append-only table whose UNIQUE(stream, version) constraint
turns optimistic concurrency into something the database enforces for us.
"""
from __future__ import annotations

import json
import sqlite3

from event_sourcing import ConcurrencyError, Event


class SqliteEventStore:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            stream TEXT NOT NULL, version INTEGER NOT NULL, type TEXT NOT NULL,
            data TEXT NOT NULL, schema INTEGER NOT NULL DEFAULT 2,
            UNIQUE (stream, version))""")

    @staticmethod
    def _event(row: tuple) -> Event:
        seq, stream, version, typ, data, schema = row
        return Event(seq - 1, stream, version, typ, json.loads(data), schema)

    def version(self, stream: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM events WHERE stream = ?", (stream,)).fetchone()[0]

    def append(self, stream: str, events: list[tuple[str, dict]], expected_version: int) -> list[Event]:
        """All events are inserted in one transaction. A concurrent writer that took the same version number
        violates the UNIQUE constraint, the whole batch is rolled back, and we raise ConcurrencyError."""
        try:
            with self.db:
                for i, (typ, data) in enumerate(events, start=1):
                    self.db.execute("INSERT INTO events (stream, version, type, data) VALUES (?, ?, ?, ?)",
                                    (stream, expected_version + i, typ, json.dumps(data)))
        except sqlite3.IntegrityError as e:
            raise ConcurrencyError(f"{stream}: version {expected_version + 1} already taken") from e
        rows = self.db.execute("SELECT seq, stream, version, type, data, schema FROM events WHERE stream = ? AND version > ? "
                               "ORDER BY version", (stream, expected_version)).fetchall()
        return [self._event(r) for r in rows]

    def read(self, stream: str, upto: int | None = None) -> list[Event]:
        q = "SELECT seq, stream, version, type, data, schema FROM events WHERE stream = ? ORDER BY version"
        rows = self.db.execute(q, (stream,)).fetchall()
        return [self._event(r) for r in (rows[:upto] if upto is not None else rows)]

    @property
    def log(self) -> list[Event]:
        rows = self.db.execute("SELECT seq, stream, version, type, data, schema FROM events ORDER BY seq").fetchall()
        return [self._event(r) for r in rows]

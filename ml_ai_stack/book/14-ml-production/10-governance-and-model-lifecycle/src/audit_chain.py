"""A tamper-evident audit log: each entry carries the hash of the previous one (chapter 14.10)."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

GENESIS = "0" * 64


def entry_hash(entry: dict[str, Any]) -> str:
    """SHA-256 over the canonical JSON of every field except 'hash' itself."""
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


class AuditLog:
    """Append-only log. Changing, deleting or reordering any past entry breaks `verify`."""

    def __init__(self, path: str | os.PathLike | None = None, clock: Callable[[], float] = time.time):
        self.path = Path(path) if path else None
        self.clock = clock
        self.entries: list[dict[str, Any]] = []
        if self.path and self.path.exists():
            self.entries = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    @property
    def head(self) -> str:
        """Hash of the last entry. Publishing it somewhere you do not control anchors the log."""
        return self.entries[-1]["hash"] if self.entries else GENESIS

    def append(self, actor: str, action: str, subject: str, **details: Any) -> dict[str, Any]:
        entry = {"seq": len(self.entries) + 1, "time": self.clock(), "actor": actor, "action": action,
                 "subject": subject, "details": details, "prev": self.head}
        entry["hash"] = entry_hash(entry)
        self.entries.append(entry)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        return entry

    def verify(self, expected_head: str | None = None) -> int | None:
        """Return None if the chain is intact, else the 1-based number of the first bad entry.

        If `expected_head` is given (a hash you stored elsewhere), a log that was truncated or
        rewritten end to end, with all hashes recomputed, is caught too.
        """
        prev = GENESIS
        for i, e in enumerate(self.entries, start=1):
            if e["seq"] != i or e["prev"] != prev or e["hash"] != entry_hash(e):
                return i
            prev = e["hash"]
        if expected_head is not None and prev != expected_head:
            return len(self.entries) + 1
        return None

    def query(self, subject: str | None = None, action: str | None = None, actor: str | None = None):
        return [e for e in self.entries
                if (subject is None or e["subject"] == subject)
                and (action is None or e["action"] == action)
                and (actor is None or e["actor"] == actor)]

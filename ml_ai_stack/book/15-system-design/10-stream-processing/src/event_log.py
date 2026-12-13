"""A tiny Kafka-style partitioned log: producers append, consumer groups track offsets.

What it models: an append-only log per partition, each record has an offset;
records with the same key go to the same partition, so order is kept per key
and only per key; consumer groups keep their own committed offsets, so any
number of groups can read the same data and any group can rewind and replay;
compaction keeps the last record for every key. What it leaves out:
replication, disks, networks, rebalancing.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Record:
    partition: int
    offset: int
    key: str
    value: Any            # None is a tombstone: "this key was deleted"


class Broker:
    def __init__(self, partitions: int = 3):
        self.logs: list[list[Record]] = [[] for _ in range(partitions)]
        self.committed: dict[tuple[str, int], int] = {}          # (group, partition) -> next offset to read

    @property
    def partitions(self) -> int:
        return len(self.logs)

    def partition_of(self, key: str) -> int:
        return zlib.crc32(key.encode()) % self.partitions

    def produce(self, key: str, value: Any) -> Record:
        p = self.partition_of(key)
        rec = Record(p, len(self.logs[p]), key, value)
        self.logs[p].append(rec)
        return rec

    def poll(self, group: str, partition: int, max_records: int = 10) -> list[Record]:
        """Records after the group's committed offset. Does not move the offset: call `commit`."""
        start = self.committed.get((group, partition), 0)
        return self.logs[partition][start:start + max_records]

    def commit(self, group: str, partition: int, next_offset: int) -> None:
        self.committed[(group, partition)] = next_offset

    def seek(self, group: str, partition: int, offset: int) -> None:
        """Rewind (or skip ahead): this is what makes replay possible."""
        self.committed[(group, partition)] = offset

    def lag(self, group: str) -> int:
        """Records written but not yet committed by the group, summed over partitions."""
        return sum(len(log) - self.committed.get((group, p), 0) for p, log in enumerate(self.logs))

    def compact(self) -> None:
        """Log compaction: keep only the latest record of each key (and drop keys whose latest is a tombstone).
        Offsets of the survivors are unchanged, so consumers' offsets stay valid."""
        for p, log in enumerate(self.logs):
            latest: dict[str, Record] = {}
            for rec in log:
                latest[rec.key] = rec
            keep = {r.offset for r in latest.values() if r.value is not None}
            self.logs[p] = [r for r in log if r.offset in keep]

    def materialize(self) -> dict[str, Any]:
        """Replay everything into a key -> latest value table (a changelog turned back into a table)."""
        table: dict[str, Any] = {}
        for log in self.logs:
            for rec in log:
                if rec.value is None:
                    table.pop(rec.key, None)
                else:
                    table[rec.key] = rec.value
        return table


class AckQueue:
    """The older queue model: a message is deleted once acknowledged, so it cannot be replayed."""
    def __init__(self) -> None:
        self.items: list[Any] = []

    def send(self, msg: Any) -> None:
        self.items.append(msg)

    def receive_and_ack(self) -> Any | None:
        return self.items.pop(0) if self.items else None

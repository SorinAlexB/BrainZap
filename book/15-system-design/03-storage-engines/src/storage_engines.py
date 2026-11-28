"""Tiny storage engines with I/O counters, from chapter 15.3: an append-only log
with a hash index (Bitcask style), an LSM tree (memtable, SSTables, Bloom
filters, size-tiered compaction), a B+tree with a page write counter, and
row versus column layouts.

"Disk" is modelled by counters. Every engine reports bytes written and bytes
read, so write amplification (bytes written per byte of user data) and read
amplification (blocks read per lookup) can be compared on the same workload.
Keys and values are strings; one stored entry costs len(key) + len(value) + 8
bytes (an 8-byte header with the two lengths)."""
from __future__ import annotations

import bisect
import hashlib
import heapq
import math
import struct
from dataclasses import dataclass

import numpy as np

HEADER = struct.Struct(">II")      # key length, value length
TOMBSTONE_LEN = 0xFFFFFFFF         # value length that marks a deletion
HEADER_BYTES = HEADER.size


def entry_bytes(key: str, value: str | None) -> int:
    """Stored size of one entry (a deletion marker stores no value)."""
    return HEADER_BYTES + len(key.encode()) + (0 if value is None else len(value.encode()))


@dataclass
class IOStats:
    """What an engine did to its storage."""
    user_bytes: int = 0       # bytes of entries the application asked to store
    log_bytes: int = 0        # appends to the data log (hash log) or write-ahead log
    flush_bytes: int = 0      # memtable flushed to a new SSTable
    compact_bytes: int = 0    # rewritten by compaction
    page_bytes: int = 0       # whole pages written (B-tree)
    block_reads: int = 0
    bytes_read: int = 0

    @property
    def bytes_written(self) -> int:
        return self.log_bytes + self.flush_bytes + self.compact_bytes + self.page_bytes

    @property
    def write_amplification(self) -> float:
        """Bytes written to storage per byte the application wrote."""
        return self.bytes_written / self.user_bytes if self.user_bytes else 0.0


# ------------------------------------------------- append-only log, hash index

class HashLogStore:
    """Append-only segments plus an in-memory hash index key -> location of the
    newest record. A get costs one read, a put one sequential append."""

    def __init__(self, max_segment_bytes: int = 1 << 20) -> None:
        self.max_segment_bytes = max_segment_bytes
        self.segments: list[bytearray] = [bytearray()]
        self.index: dict[str, tuple[int, int]] = {}      # key -> (segment, offset)
        self.stats = IOStats()

    def _append(self, key: str, value: str | None) -> None:
        if len(self.segments[-1]) >= self.max_segment_bytes:
            self.segments.append(bytearray())
        kb = key.encode()
        vb = b"" if value is None else value.encode()
        seg = self.segments[-1]
        offset = len(seg)
        seg += HEADER.pack(len(kb), TOMBSTONE_LEN if value is None else len(vb)) + kb + vb
        self.stats.log_bytes += HEADER_BYTES + len(kb) + len(vb)
        if value is None:
            self.index.pop(key, None)
        else:
            self.index[key] = (len(self.segments) - 1, offset)

    def put(self, key: str, value: str) -> None:
        self.stats.user_bytes += entry_bytes(key, value)
        self._append(key, value)

    def delete(self, key: str) -> None:
        self._append(key, None)

    def get(self, key: str) -> str | None:
        loc = self.index.get(key)
        if loc is None:
            return None                       # absent keys cost no disk read
        seg, off = loc
        klen, vlen = HEADER.unpack_from(self.segments[seg], off)
        self.stats.block_reads += 1
        self.stats.bytes_read += HEADER_BYTES + klen + vlen
        start = off + HEADER_BYTES + klen
        return bytes(self.segments[seg][start:start + vlen]).decode()

    def size_bytes(self) -> int:
        return sum(len(s) for s in self.segments)

    def compact(self) -> None:
        """Rewrite all closed segments keeping only the newest record of each
        live key; the active (last) segment is left alone."""
        if len(self.segments) < 2:
            return
        closed, active = self.segments[:-1], self.segments[-1]
        new_segments: list[bytearray] = [bytearray()]
        new_index: dict[str, tuple[int, int]] = {}
        for key, (seg, off) in sorted(self.index.items(), key=lambda kv: kv[1]):
            if seg == len(self.segments) - 1:
                continue
            klen, vlen = HEADER.unpack_from(closed[seg], off)
            record = bytes(closed[seg][off:off + HEADER_BYTES + klen + vlen])
            if len(new_segments[-1]) >= self.max_segment_bytes:
                new_segments.append(bytearray())
            new_index[key] = (len(new_segments) - 1, len(new_segments[-1]))
            new_segments[-1] += record
            self.stats.compact_bytes += len(record)
            self.stats.bytes_read += len(record)
        shift = len(new_segments)
        for key, (seg, off) in self.index.items():
            if seg == len(self.segments) - 1:
                new_index[key] = (shift, off)
        self.segments = new_segments + [active]
        self.index = new_index

    def rebuild_index(self) -> dict[str, tuple[int, int]]:
        """Crash recovery: scan every segment from oldest to newest; later
        records win and tombstones remove the key."""
        index: dict[str, tuple[int, int]] = {}
        for s, seg in enumerate(self.segments):
            off = 0
            while off < len(seg):
                klen, vlen = HEADER.unpack_from(seg, off)
                key = bytes(seg[off + HEADER_BYTES:off + HEADER_BYTES + klen]).decode()
                if vlen == TOMBSTONE_LEN:
                    index.pop(key, None)
                    off += HEADER_BYTES + klen
                else:
                    index[key] = (s, off)
                    off += HEADER_BYTES + klen + vlen
        return index


# ------------------------------------------------------------- Bloom filter

class BloomFilter:
    """A bit array and k hash functions. `might_contain` has no false
    negatives; false positives happen with a predictable probability."""

    def __init__(self, n_items: int, bits_per_item: int = 10) -> None:
        self.m = max(8, n_items * bits_per_item)
        self.k = max(1, round(bits_per_item * math.log(2)))
        self.bits = bytearray((self.m + 7) // 8)

    def _positions(self, key: str):
        d = hashlib.blake2b(key.encode(), digest_size=16).digest()
        h1, h2 = int.from_bytes(d[:8], "big"), int.from_bytes(d[8:], "big") | 1
        return ((h1 + i * h2) % self.m for i in range(self.k))

    def add(self, key: str) -> None:
        for p in self._positions(key):
            self.bits[p >> 3] |= 1 << (p & 7)

    def might_contain(self, key: str) -> bool:
        return all(self.bits[p >> 3] >> (p & 7) & 1 for p in self._positions(key))


def bloom_false_positive_rate(n: int, m: int, k: int) -> float:
    """Standard approximation (1 - e^(-kn/m))^k for n items, m bits, k hashes."""
    return (1 - math.exp(-k * n / m)) ** k


# --------------------------------------------------------------- LSM tree

class SSTable:
    """An immutable sorted run of entries cut into blocks. Memory holds only the
    first key of each block (a sparse index) and the Bloom filter; a lookup
    reads at most one block."""

    def __init__(self, items: list[tuple[str, str | None]], block_entries: int, bits_per_key: int,
                 stats: IOStats) -> None:
        self.keys = [k for k, _ in items]
        self.values = [v for _, v in items]
        self.block_entries = block_entries
        self.stats = stats
        self.sparse = self.keys[::block_entries]
        self.bloom = None
        if bits_per_key:
            self.bloom = BloomFilter(len(items), bits_per_key)
            for k in self.keys:
                self.bloom.add(k)
        self.size_bytes = sum(entry_bytes(k, v) for k, v in items)

    def __len__(self) -> int:
        return len(self.keys)

    def _block_bytes(self, lo: int, hi: int) -> int:
        return sum(entry_bytes(self.keys[i], self.values[i]) for i in range(lo, hi))

    def get(self, key: str) -> tuple[bool, str | None]:
        """(found, value). value None with found True is a tombstone."""
        if self.bloom is not None and not self.bloom.might_contain(key):
            return False, None
        b = bisect.bisect_right(self.sparse, key) - 1
        if b < 0:
            return False, None
        lo, hi = b * self.block_entries, min(len(self.keys), (b + 1) * self.block_entries)
        self.stats.block_reads += 1
        self.stats.bytes_read += self._block_bytes(lo, hi)
        i = bisect.bisect_left(self.keys, key, lo, hi)
        if i < hi and self.keys[i] == key:
            return True, self.values[i]
        return False, None

    def scan(self, lo_key: str, hi_key: str) -> list[tuple[str, str | None]]:
        """Entries with lo_key <= key < hi_key; counts the blocks touched."""
        i = bisect.bisect_left(self.keys, lo_key)
        j = bisect.bisect_left(self.keys, hi_key)
        if i < j:
            first, last = i // self.block_entries, (j - 1) // self.block_entries
            self.stats.block_reads += last - first + 1
            self.stats.bytes_read += self._block_bytes(first * self.block_entries,
                                                       min(len(self.keys), (last + 1) * self.block_entries))
        return list(zip(self.keys[i:j], self.values[i:j]))


def merge_runs(runs: list[list[tuple[str, str | None]]], drop_tombstones: bool) -> list[tuple[str, str | None]]:
    """Merge sorted runs, oldest first, newest value of a key wins. This is
    the merge step of merge sort; tombstones are dropped only when no older
    data can exist below."""
    streams = [[(k, age, v) for k, v in run] for age, run in enumerate(reversed(runs))]   # age 0 = newest
    out: list[tuple[str, str | None]] = []
    last = None
    for k, _, v in heapq.merge(*streams):          # k-way merge: by key, then newest first
        if k == last:
            continue
        last = k
        if v is None and drop_tombstones:
            continue
        out.append((k, v))
    return out


class LSMTree:
    """Memtable plus levels of SSTables, size-tiered: when a level holds
    `fanout` tables they are merged into one table of the next level, so each
    entry is rewritten about once per level."""

    def __init__(self, memtable_limit: int = 256, fanout: int = 4, block_entries: int = 16,
                 bits_per_key: int = 10, compaction: bool = True) -> None:
        self.memtable: dict[str, str | None] = {}
        self.memtable_limit = memtable_limit
        self.fanout = fanout
        self.block_entries = block_entries
        self.bits_per_key = bits_per_key
        self.compaction = compaction
        self.levels: list[list[SSTable]] = [[]]
        self.stats = IOStats()

    def _write(self, key: str, value: str | None) -> None:
        self.stats.log_bytes += entry_bytes(key, value)          # write-ahead log append
        self.memtable[key] = value
        if len(self.memtable) >= self.memtable_limit:
            self.flush()

    def put(self, key: str, value: str) -> None:
        self.stats.user_bytes += entry_bytes(key, value)
        self._write(key, value)

    def delete(self, key: str) -> None:
        self._write(key, None)

    def flush(self) -> None:
        if not self.memtable:
            return
        items = sorted(self.memtable.items())
        table = SSTable(items, self.block_entries, self.bits_per_key, self.stats)
        self.stats.flush_bytes += table.size_bytes
        self.levels[0].append(table)
        self.memtable = {}
        self._compact()

    def _compact(self) -> None:
        if not self.compaction:
            return
        level = 0
        while level < len(self.levels) and len(self.levels[level]) >= self.fanout:
            if level + 1 == len(self.levels):
                self.levels.append([])
            runs = [list(zip(t.keys, t.values)) for t in self.levels[level]]
            self.stats.bytes_read += sum(t.size_bytes for t in self.levels[level])
            bottom = all(not lv for lv in self.levels[level + 1:])
            merged = merge_runs(runs, drop_tombstones=bottom)
            new = SSTable(merged, self.block_entries, self.bits_per_key, self.stats)
            self.stats.compact_bytes += new.size_bytes
            self.levels[level] = []
            self.levels[level + 1].append(new)
            level += 1

    def tables_newest_first(self):
        for lv in self.levels:
            yield from reversed(lv)

    def get(self, key: str) -> str | None:
        if key in self.memtable:
            return self.memtable[key]
        for table in self.tables_newest_first():
            found, value = table.get(key)
            if found:
                return value
        return None

    def scan(self, lo_key: str, hi_key: str) -> list[tuple[str, str]]:
        """Live entries with lo_key <= key < hi_key in key order."""
        runs = [t.scan(lo_key, hi_key) for t in reversed(list(self.tables_newest_first()))]   # oldest first
        runs.append(sorted((k, v) for k, v in self.memtable.items() if lo_key <= k < hi_key))
        return merge_runs(runs, drop_tombstones=True)

    def n_tables(self) -> int:
        return sum(len(lv) for lv in self.levels)

    def stored_entries(self) -> int:
        return sum(len(t) for lv in self.levels for t in lv)

    def levels_shape(self) -> list[int]:
        return [len(lv) for lv in self.levels]


# ------------------------------------------------------------------ B+tree

class _Node:
    __slots__ = ("pid", "leaf", "keys", "vals", "kids", "next")

    def __init__(self, pid: int, leaf: bool) -> None:
        self.pid, self.leaf = pid, leaf
        self.keys: list[str] = []
        self.vals: list[str] = []          # leaf only
        self.kids: list[_Node] = []        # internal only
        self.next: _Node | None = None     # leaf chain for range scans


class BTree:
    """A B+tree: values in leaves, separators above, leaves chained. A page
    holds up to `max_keys` keys. Changed pages are written whole (`page_bytes`
    each) when `flush()` runs, which happens every `flush_every` puts; a
    write-ahead log append of each entry is also counted. Deletion only
    removes the entry (pages are never merged)."""

    def __init__(self, max_keys: int = 100, page_bytes: int = 4096, flush_every: int = 1) -> None:
        if max_keys < 3:
            raise ValueError("max_keys must be at least 3")
        self.max_keys, self.page_bytes, self.flush_every = max_keys, page_bytes, flush_every
        self._next_pid = 0
        self.root = self._new(True)
        self.dirty: set[int] = {self.root.pid}
        self.since_flush = 0
        self.stats = IOStats()
        self.n_pages = 1

    def _new(self, leaf: bool) -> _Node:
        node = _Node(self._next_pid, leaf)
        self._next_pid += 1
        return node

    def height(self) -> int:
        h, node = 1, self.root
        while not node.leaf:
            node, h = node.kids[0], h + 1
        return h

    def _find_leaf(self, key: str, count_reads: bool) -> _Node:
        node = self.root
        while True:
            if count_reads:
                self.stats.block_reads += 1
                self.stats.bytes_read += self.page_bytes
            if node.leaf:
                return node
            node = node.kids[bisect.bisect_right(node.keys, key)]

    def get(self, key: str) -> str | None:
        leaf = self._find_leaf(key, True)
        i = bisect.bisect_left(leaf.keys, key)
        return leaf.vals[i] if i < len(leaf.keys) and leaf.keys[i] == key else None

    def put(self, key: str, value: str) -> None:
        self.stats.user_bytes += entry_bytes(key, value)
        self.stats.log_bytes += entry_bytes(key, value)       # write-ahead log
        split = self._insert(self.root, key, value)
        if split is not None:
            sep, right = split
            new_root = self._new(False)
            new_root.keys, new_root.kids = [sep], [self.root, right]
            self.root = new_root
            self.dirty.add(new_root.pid)
            self.n_pages += 1
        self.since_flush += 1
        if self.since_flush >= self.flush_every:
            self.flush()

    def _insert(self, node: _Node, key: str, value: str):
        if node.leaf:
            self.dirty.add(node.pid)
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                node.vals[i] = value
                return None
            node.keys.insert(i, key)
            node.vals.insert(i, value)
            if len(node.keys) <= self.max_keys:
                return None
            mid = len(node.keys) // 2
            right = self._new(True)
            right.keys, right.vals = node.keys[mid:], node.vals[mid:]
            node.keys, node.vals = node.keys[:mid], node.vals[:mid]
            right.next, node.next = node.next, right
            self.dirty.add(right.pid)
            self.n_pages += 1
            return right.keys[0], right
        i = bisect.bisect_right(node.keys, key)
        split = self._insert(node.kids[i], key, value)
        if split is None:
            return None
        sep, right = split
        self.dirty.add(node.pid)               # a parent changes only when a child split
        node.keys.insert(i, sep)
        node.kids.insert(i + 1, right)
        if len(node.keys) <= self.max_keys:
            return None
        mid = len(node.keys) // 2
        up = node.keys[mid]
        new = self._new(False)
        new.keys, new.kids = node.keys[mid + 1:], node.kids[mid + 1:]
        node.keys, node.kids = node.keys[:mid], node.kids[:mid + 1]
        self.dirty.add(new.pid)
        self.n_pages += 1
        return up, new

    def delete(self, key: str) -> bool:
        leaf = self._find_leaf(key, False)
        i = bisect.bisect_left(leaf.keys, key)
        if i < len(leaf.keys) and leaf.keys[i] == key:
            del leaf.keys[i], leaf.vals[i]
            self.dirty.add(leaf.pid)
            self.stats.log_bytes += entry_bytes(key, None)
            return True
        return False

    def flush(self) -> None:
        """Write every changed page once, whole."""
        self.stats.page_bytes += len(self.dirty) * self.page_bytes
        self.dirty = set()
        self.since_flush = 0

    def scan(self, lo_key: str, hi_key: str) -> list[tuple[str, str]]:
        """Entries with lo_key <= key < hi_key: one descent, then follow leaf links."""
        leaf = self._find_leaf(lo_key, True)
        out: list[tuple[str, str]] = []
        while leaf is not None:
            for k, v in zip(leaf.keys, leaf.vals):
                if k >= hi_key:
                    return out
                if k >= lo_key:
                    out.append((k, v))
            leaf = leaf.next
            if leaf is not None:
                self.stats.block_reads += 1
                self.stats.bytes_read += self.page_bytes
        return out

    def check_invariants(self) -> None:
        """Raise AssertionError if the tree is malformed: sorted keys, all
        leaves at the same depth, separators bracket their subtrees."""
        depths: set[int] = set()

        def walk(node: _Node, lo, hi, depth: int) -> None:
            assert node.keys == sorted(node.keys)
            assert all((lo is None or k >= lo) and (hi is None or k < hi) for k in node.keys)
            assert len(node.keys) <= self.max_keys
            if node.leaf:
                depths.add(depth)
                return
            assert len(node.kids) == len(node.keys) + 1
            bounds = [lo] + node.keys + [hi]
            for kid, a, b in zip(node.kids, bounds, bounds[1:]):
                walk(kid, a, b, depth + 1)

        walk(self.root, None, None, 1)
        assert len(depths) == 1


# --------------------------------------------------- columns versus rows

def scan_bytes_row_layout(n_rows: int, n_cols: int, width: int) -> int:
    """Bytes read to scan one column when rows are stored one after another:
    every row is read in full."""
    return n_rows * n_cols * width


def scan_bytes_column_layout(n_rows: int, n_cols_needed: int, width: int) -> int:
    """Bytes read when each column is stored separately: only the needed columns."""
    return n_rows * n_cols_needed * width


def rle_encode(values: np.ndarray) -> list[tuple[int, int]]:
    """Run-length encoding as (value, run length) pairs."""
    if len(values) == 0:
        return []
    change = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(values)]))
    return [(int(values[s]), int(e - s)) for s, e in zip(starts, ends)]


def rle_decode(runs: list[tuple[int, int]]) -> np.ndarray:
    return np.repeat([v for v, _ in runs], [n for _, n in runs]) if runs else np.array([], dtype=int)


def bitmaps(column: np.ndarray) -> dict[int, np.ndarray]:
    """One boolean bitmap per distinct value of a low-cardinality column."""
    return {int(v): column == v for v in np.unique(column)}

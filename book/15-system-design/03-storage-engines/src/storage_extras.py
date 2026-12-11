"""Extra storage-engine ideas for chapter 15.3: a checksummed log that survives
a torn write, a copy-on-write B-tree, compaction debt, Z-order keys for
multi-dimensional range queries, and fuzzy search by walking a trie."""
from __future__ import annotations

import bisect
import struct
import zlib
from dataclasses import dataclass, field

# ------------------------------------------------ checksummed append-only log

REC = struct.Struct(">III")          # key length, value length, crc32 of key+value


class ChecksumLog:
    """An append-only log whose records carry a CRC32. After a crash the tail of
    the file may hold a half-written record; `recover` replays the log and
    stops at the first record that is short or whose checksum does not match."""

    def __init__(self) -> None:
        self.data = bytearray()

    def put(self, key: str, value: str) -> None:
        kb, vb = key.encode(), value.encode()
        self.data += REC.pack(len(kb), len(vb), zlib.crc32(kb + vb)) + kb + vb

    @staticmethod
    def recover(raw: bytes) -> tuple[dict[str, str], int, bool]:
        """Return (key -> newest value, bytes of valid log, torn tail found?)."""
        state: dict[str, str] = {}
        off = 0
        while off < len(raw):
            if off + REC.size > len(raw):
                return state, off, True
            klen, vlen, crc = REC.unpack_from(raw, off)
            end = off + REC.size + klen + vlen
            body = raw[off + REC.size:end]
            if end > len(raw) or zlib.crc32(body) != crc:
                return state, off, True
            state[body[:klen].decode()] = body[klen:].decode()
            off = end
        return state, off, False


# ------------------------------------------------- copy-on-write B+tree

Node = tuple  # ("L", keys, values) or ("I", separators, children); never mutated


def cow_get(root: Node, key):
    node = root
    while node[0] == "I":
        node = node[2][bisect.bisect_right(node[1], key)]
    i = bisect.bisect_left(node[1], key)
    return node[2][i] if i < len(node[1]) and node[1][i] == key else None


def _insert(node: Node, key, value, max_keys: int, copied: list[int]):
    """Return (new_node,) or (left, separator, right) after a split."""
    copied[0] += 1                                    # every node on the path is rewritten as a new node
    if node[0] == "L":
        keys, vals = list(node[1]), list(node[2])
        i = bisect.bisect_left(keys, key)
        if i < len(keys) and keys[i] == key:
            vals[i] = value
        else:
            keys.insert(i, key)
            vals.insert(i, value)
        if len(keys) <= max_keys:
            return (("L", tuple(keys), tuple(vals)),)
        mid = len(keys) // 2
        copied[0] += 1
        return (("L", tuple(keys[:mid]), tuple(vals[:mid])), keys[mid], ("L", tuple(keys[mid:]), tuple(vals[mid:])))
    seps, kids = list(node[1]), list(node[2])
    i = bisect.bisect_right(seps, key)
    res = _insert(kids[i], key, value, max_keys, copied)
    kids[i:i + 1] = [res[0]] if len(res) == 1 else [res[0], res[2]]
    if len(res) == 3:
        seps.insert(i, res[1])
    if len(seps) <= max_keys:
        return (("I", tuple(seps), tuple(kids)),)
    mid = len(seps) // 2
    copied[0] += 1
    return (("I", tuple(seps[:mid]), tuple(kids[:mid + 1])), seps[mid], ("I", tuple(seps[mid + 1:]), tuple(kids[mid + 1:])))


def insert_cow(root: Node, key, value, max_keys: int = 4) -> tuple[Node, int]:
    """Insert without modifying any existing node. Returns (new root, number of
    nodes written). The old root still describes the tree as it was, so holding
    on to it is a free snapshot; the nodes it shares with the new tree are not copied."""
    copied = [0]
    res = _insert(root, key, value, max_keys, copied)
    if len(res) == 1:
        return res[0], copied[0]
    copied[0] += 1
    return ("I", (res[1],), (res[0], res[2])), copied[0]


EMPTY_TREE: Node = ("L", (), ())


def cow_height(root: Node) -> int:
    h = 1
    while root[0] == "I":
        root, h = root[2][0], h + 1
    return h


def cow_items(root: Node) -> list[tuple]:
    if root[0] == "L":
        return list(zip(root[1], root[2]))
    return [kv for kid in root[2] for kv in cow_items(kid)]


# --------------------------------------------------- LSM compaction debt

def compaction_debt(write_per_tick: int, merge_budget: int, ticks: int, fanout: int = 4) -> list[int]:
    """Number of SSTables after each tick. Every tick one memtable of
    `write_per_tick` bytes is flushed as a new table. Compaction may rewrite at
    most `merge_budget` bytes per tick (unused budget carries over); it merges
    `fanout` tables of equal size into one, smallest first. If merging cannot
    keep up with flushing, the table count, and so the read amplification,
    grows without bound."""
    tables: list[int] = []
    budget = 0
    counts = []
    for _ in range(ticks):
        tables.append(write_per_tick)
        budget += merge_budget
        while True:
            tables.sort()
            group = tables[:fanout]
            if len(group) == fanout and group[0] == group[-1] and budget >= sum(group):
                budget -= sum(group)
                tables = tables[fanout:] + [sum(group)]
            else:
                break
        counts.append(len(tables))
    return counts


# -------------------------------------------------------- Z-order keys

def z_key(coords: tuple[int, ...], bits: int) -> int:
    """Interleave the bits of integer coordinates (Morton code). Bit b of
    coordinate d lands at position b * dims + d (d = 0 is the lowest)."""
    dims = len(coords)
    z = 0
    for b in range(bits):
        for d, c in enumerate(coords):
            z |= ((c >> b) & 1) << (b * dims + d)
    return z


def z_decode(z: int, dims: int, bits: int) -> tuple[int, ...]:
    return tuple(sum(((z >> (b * dims + d)) & 1) << b for b in range(bits)) for d in range(dims))


def bucket(value: float, lo: float, hi: float, bits: int) -> int:
    """Map value in [lo, hi) to an integer in [0, 2**bits)."""
    n = 1 << bits
    return min(n - 1, max(0, int((value - lo) / (hi - lo) * n)))


def box_query_z(sorted_z: list[int], lo: tuple[int, ...], hi: tuple[int, ...], bits: int) -> tuple[list[int], int]:
    """All keys whose decoded coordinates lie in the box lo..hi (inclusive),
    found on a 1-D sorted list. Z-order is monotone in every coordinate, so
    the box sits between z(lo) and z(hi); that whole range is scanned, and
    every key in it is checked. Returns (matches, keys scanned)."""
    a, b = z_key(lo, bits), z_key(hi, bits)
    i, j = bisect.bisect_left(sorted_z, a), bisect.bisect_right(sorted_z, b)
    dims = len(lo)
    out = []
    for z in sorted_z[i:j]:
        c = z_decode(z, dims, bits)
        if all(l <= x <= h for x, l, h in zip(c, lo, hi)):
            out.append(z)
    return out, j - i


# ------------------------------------------------ fuzzy search in a trie

@dataclass
class TrieNode:
    children: dict[str, "TrieNode"] = field(default_factory=dict)
    word: str | None = None


def trie_build(words) -> TrieNode:
    root = TrieNode()
    for w in words:
        node = root
        for ch in w:
            node = node.children.setdefault(ch, TrieNode())
        node.word = w
    return root


def trie_count(node: TrieNode) -> int:
    return 1 + sum(trie_count(c) for c in node.children.values())


def fuzzy_search(root: TrieNode, query: str, max_dist: int) -> tuple[dict[str, int], int]:
    """Words within `max_dist` edits (insert, delete, substitute) of `query`.
    Walk the trie depth first, carrying one row of the edit-distance table:
    row[j] is the distance between the path so far and query[:j]. A branch is
    dropped when every entry of its row exceeds `max_dist`. Returns
    ({word: distance}, trie nodes visited)."""
    found: dict[str, int] = {}
    visited = 0

    def walk(node: TrieNode, ch: str, prev: list[int]) -> None:
        nonlocal visited
        visited += 1
        row = [prev[0] + 1]
        for j in range(1, len(query) + 1):
            row.append(min(row[j - 1] + 1, prev[j] + 1, prev[j - 1] + (query[j - 1] != ch)))
        if node.word is not None and row[-1] <= max_dist:
            found[node.word] = row[-1]
        if min(row) <= max_dist:
            for c, child in node.children.items():
                walk(child, c, row)

    first = list(range(len(query) + 1))
    visited += 1
    if root.word is not None and first[-1] <= max_dist:
        found[root.word] = first[-1]
    for c, child in root.children.items():
        walk(child, c, first)
    return found, visited


def edit_distance_rows(a: str, b: str) -> int:
    """Plain Levenshtein distance, the brute-force reference for `fuzzy_search`
    (chapter 1.9 derives it)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

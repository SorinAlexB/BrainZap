"""Reference solutions for the chapter 15.3 exercises.

Exercise 1 (written part). Sizing p = 1% needs 9.6 bits per key, so 10 bits
(k = 7); p = 0.1% needs 14.4, so 15 bits. Each extra bit per key divides the
false-positive rate by about 1 / 0.6185 = 1.6.

Exercise 2 (written part). With 100 keys per page a tree of height 2 holds up
to 101 leaves of 100 entries = 10,100 entries; height 3 holds up to 1,020,100.
Height grows by one each time the entry count grows by a factor of about the
branching factor.

Exercise 3 (written part). With a fan-out of f, a flush is like adding 1 to a
counter written in base f: level 0 is the lowest digit, and a merge is a carry
into the next digit. After n flushes the tables per level are the base-f digits
of n (lowest digit first).

Exercise 4 (written part). Real logs put a checksum on each record so a torn
write is detected; here we only detect a record that is cut short.

Exercise 5 (written part). A larger fan-out rewrites each entry in fewer
merges, so write amplification falls; but more tables wait before they are
merged, so a read checks more of them. This is the write-versus-read trade-off
that compaction strategies tune.
"""
from __future__ import annotations

import math

from storage_engines import HEADER, HEADER_BYTES, TOMBSTONE_LEN, LSMTree


def bloom_bits_for_fp(p: float) -> tuple[int, int]:
    """Smallest whole bits per key and the matching k for target false-positive rate p."""
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    bits = math.ceil(-math.log(p) / math.log(2) ** 2)
    return bits, max(1, round(bits * math.log(2)))


def min_btree_height(n_entries: int, max_keys: int) -> int:
    """Fewest levels a B+tree with at most `max_keys` keys per page needs for `n_entries`."""
    if n_entries < 0 or max_keys < 3:
        raise ValueError("need n_entries >= 0 and max_keys >= 3")
    leaves = max(1, math.ceil(n_entries / max_keys))
    height, reach = 1, 1
    while reach < leaves:
        reach *= max_keys + 1
        height += 1
    return height


def predict_levels_shape(n_flushes: int, fanout: int) -> list[int]:
    """Tables per level of a tiered LSM tree after `n_flushes` memtable flushes."""
    if fanout < 2 or n_flushes < 0:
        raise ValueError("need fanout >= 2 and n_flushes >= 0")
    digits = []
    while n_flushes:
        n_flushes, d = divmod(n_flushes, fanout)
        digits.append(d)
    return digits or [0]


def rebuild_index_tolerant(segments: list[bytearray]) -> dict[str, tuple[int, int]]:
    """Like HashLogStore.rebuild_index but stops at a record that was cut short
    by a crash (the torn tail of the last segment) instead of failing."""
    index: dict[str, tuple[int, int]] = {}
    for s, seg in enumerate(segments):
        off = 0
        while off + HEADER_BYTES <= len(seg):
            klen, vlen = HEADER.unpack_from(seg, off)
            body = klen + (0 if vlen == TOMBSTONE_LEN else vlen)
            if off + HEADER_BYTES + body > len(seg):
                break
            key = bytes(seg[off + HEADER_BYTES:off + HEADER_BYTES + klen]).decode()
            if vlen == TOMBSTONE_LEN:
                index.pop(key, None)
            else:
                index[key] = (s, off)
            off += HEADER_BYTES + body
    return index


def lsm_tradeoff(fanouts: list[int], keys: list[str], values: list[str], probe: list[str]) -> list[tuple[int, float, float]]:
    """For each fan-out: (fanout, write amplification, blocks read per get of `probe`)."""
    rows = []
    for f in fanouts:
        lsm = LSMTree(memtable_limit=256, fanout=f, block_entries=16, bits_per_key=10)
        for k, v in zip(keys, values):
            lsm.put(k, v)
        lsm.flush()
        lsm.stats.block_reads = 0
        for k in probe:
            lsm.get(k)
        rows.append((f, lsm.stats.write_amplification, lsm.stats.block_reads / len(probe)))
    return rows


# Exercise 6 (written part). In three dimensions the key interleaves three coordinates. The box
# between the lower and the upper corner still contains every point of the box, but it also contains
# a larger share of points outside it than in two dimensions, so the scanned-to-matching ratio is worse.
def box_query_3d(points: list[tuple[int, int, int]], lo: tuple[int, int, int], hi: tuple[int, int, int],
                 bits: int) -> tuple[list[tuple[int, int, int]], int]:
    """Z-order box query in three dimensions. Returns (matching points, keys scanned)."""
    from storage_extras import box_query_z, z_decode, z_key
    keys = sorted(z_key(p, bits) for p in points)
    found, scanned = box_query_z(keys, lo, hi, bits)
    return sorted(z_decode(z, 3, bits) for z in found), scanned

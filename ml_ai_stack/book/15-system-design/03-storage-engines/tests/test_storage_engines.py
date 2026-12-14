import random

import numpy as np
import pytest

from storage_engines import (HEADER_BYTES, BloomFilter, BTree, HashLogStore, IOStats, LSMTree, bitmaps,
                             bloom_false_positive_rate, entry_bytes, merge_runs, rle_decode, rle_encode,
                             scan_bytes_column_layout, scan_bytes_row_layout)
from storage_engines_solutions import (bloom_bits_for_fp, lsm_tradeoff, min_btree_height,
                                       predict_levels_shape, rebuild_index_tolerant)


def workload(n=3000, distinct=600, p_delete=0.15, seed=0):
    rnd = random.Random(seed)
    ops = []
    for i in range(n):
        k = f"k{rnd.randrange(distinct):05d}"
        ops.append(("del", k, None) if rnd.random() < p_delete else ("put", k, f"v{i}"))
    return ops


def apply(engine, ops):
    ref = {}
    for op, k, v in ops:
        if op == "del":
            if hasattr(engine, "delete"):
                engine.delete(k)
                ref.pop(k, None)
        else:
            engine.put(k, v)
            ref[k] = v
    return ref


def all_keys(distinct=600):
    return [f"k{j:05d}" for j in range(distinct)]


def test_entry_bytes():
    assert entry_bytes("ab", "xyz") == HEADER_BYTES + 5
    assert entry_bytes("ab", None) == HEADER_BYTES + 2


@pytest.mark.parametrize("make", [lambda: HashLogStore(2000), lambda: LSMTree(32, 4, 8),
                                  lambda: LSMTree(32, 4, 8, compaction=False), lambda: LSMTree(32, 3, 8, bits_per_key=0),
                                  lambda: BTree(5, 4096, 1), lambda: BTree(3, 4096, 50)])
def test_engines_match_a_dict(make):
    engine = make()
    ops = workload()
    ref = apply(engine, ops)
    for k in all_keys():
        assert engine.get(k) == ref.get(k)


def test_hash_log_compaction_and_recovery():
    log = HashLogStore(1000)
    ref = apply(log, workload())
    before = log.size_bytes()
    log.compact()
    assert log.size_bytes() < before
    assert all(log.get(k) == ref.get(k) for k in all_keys())
    assert log.rebuild_index() == log.index
    log.compact()                          # idempotent
    assert all(log.get(k) == ref.get(k) for k in all_keys())


def test_hash_log_absent_key_reads_nothing_and_get_reads_one_block():
    log = HashLogStore()
    log.put("a", "1")
    assert log.get("zzz") is None and log.stats.block_reads == 0
    assert log.get("a") == "1" and log.stats.block_reads == 1


def test_hash_log_write_amplification_is_one_before_compaction():
    log = HashLogStore()
    for i in range(100):
        log.put(f"k{i}", "v")
    assert log.stats.write_amplification == pytest.approx(1.0)


def test_bloom_no_false_negatives_and_rate_near_formula():
    n = 3000
    bf = BloomFilter(n, 10)
    for i in range(n):
        bf.add(f"in{i}")
    assert all(bf.might_contain(f"in{i}") for i in range(n))
    fp = sum(bf.might_contain(f"out{i}") for i in range(60_000)) / 60_000
    assert fp == pytest.approx(bloom_false_positive_rate(n, bf.m, bf.k), rel=0.25)
    assert bloom_false_positive_rate(1000, 10_000, 7) == pytest.approx(0.0082, abs=0.0005)


def test_merge_runs_newest_wins_and_tombstones():
    old = [("a", "1"), ("b", "2"), ("c", "3")]
    new = [("b", None), ("c", "30"), ("d", "4")]
    assert merge_runs([old, new], drop_tombstones=False) == [("a", "1"), ("b", None), ("c", "30"), ("d", "4")]
    assert merge_runs([old, new], drop_tombstones=True) == [("a", "1"), ("c", "30"), ("d", "4")]


def test_lsm_tombstone_survives_until_bottom():
    lsm = LSMTree(memtable_limit=4, fanout=2, block_entries=2)
    for k in "abcd":
        lsm.put(k, "x")               # flush 1
    lsm.delete("a")
    for k in "efg":
        lsm.put(k, "y")               # flush 2 -> merged into level 1 with tombstone for a
    assert lsm.get("a") is None
    lsm.flush()
    assert lsm.get("a") is None and lsm.get("b") == "x"


def test_lsm_scan_matches_reference():
    lsm = LSMTree(32, 4, 8)
    ref = apply(lsm, workload())
    expected = sorted((k, v) for k, v in ref.items() if "k00100" <= k < "k00300")
    assert lsm.scan("k00100", "k00300") == expected


def test_lsm_compaction_reduces_tables_and_space():
    ops = [o for o in workload(4000, 300, 0.0)]
    a, b = LSMTree(64, 4, 8), LSMTree(64, 4, 8, compaction=False)
    apply(a, ops)
    apply(b, ops)
    assert a.n_tables() < b.n_tables() and a.stored_entries() < b.stored_entries()
    assert b.stats.write_amplification < a.stats.write_amplification


def test_bloom_filter_saves_reads_for_absent_keys():
    ops = workload(3000, 600, 0.0)
    with_bloom, without = LSMTree(32, 4, 8, 10, compaction=False), LSMTree(32, 4, 8, 0, compaction=False)
    apply(with_bloom, ops)
    apply(without, ops)
    for e in (with_bloom, without):
        for i in range(500):
            e.get(f"zzz{i}")
    assert with_bloom.stats.block_reads < 0.2 * without.stats.block_reads


def test_btree_invariants_height_and_scan():
    t = BTree(4, 4096, 1)
    rnd = random.Random(1)
    ref = {}
    for _ in range(3000):
        k = f"k{rnd.randrange(900):05d}"
        t.put(k, k + "v")
        ref[k] = k + "v"
    t.check_invariants()
    assert t.height() >= min_btree_height(len(ref), 4)
    assert t.scan("k00100", "k00200") == sorted((k, v) for k, v in ref.items() if "k00100" <= k < "k00200")
    assert t.scan("zzz", "zzzz") == []


def test_btree_delete_and_get_counts_height_reads():
    t = BTree(4, 100, 1)
    for i in range(200):
        t.put(f"k{i:03d}", "v")
    assert t.delete("k050") and not t.delete("k050") and t.get("k050") is None
    t.stats.block_reads = 0
    t.get("k100")
    assert t.stats.block_reads == t.height()
    with pytest.raises(ValueError):
        BTree(2)


def test_btree_batching_lowers_write_amplification():
    ops = [f"k{random.Random(i).randrange(10**6):07d}" for i in range(2000)]
    amps = []
    for every in (1, 100, 2000):
        t = BTree(50, 4096, every)
        for k in ops:
            t.put(k, "value")
        t.flush()
        amps.append(t.stats.write_amplification)
    assert amps[0] > amps[1] > amps[2]
    assert amps[0] > 50      # whole 4 KB page per ~20-byte entry


def test_iostats_zero_user_bytes():
    assert IOStats().write_amplification == 0.0


def test_column_layout_and_rle_and_bitmaps():
    assert scan_bytes_row_layout(10, 5, 4) == 5 * scan_bytes_column_layout(10, 1, 4)
    col = np.array([1, 1, 2, 2, 2, 3, 1])
    assert rle_encode(col) == [(1, 2), (2, 3), (3, 1), (1, 1)]
    assert np.array_equal(rle_decode(rle_encode(col)), col)
    assert rle_encode(np.array([], dtype=int)) == [] and rle_decode([]).size == 0
    bm = bitmaps(col)
    assert np.array_equal(bm[1] | bm[3], np.isin(col, [1, 3]))
    assert sum(b.sum() for b in bm.values()) == len(col)


# ---- exercise solutions
def test_bloom_bits_for_fp():
    assert bloom_bits_for_fp(0.01) == (10, 7)
    assert bloom_bits_for_fp(0.001)[0] == 15
    bits, _ = bloom_bits_for_fp(0.05)
    bf = BloomFilter(4000, bits)
    for i in range(4000):
        bf.add(f"a{i}")
    assert sum(bf.might_contain(f"b{i}") for i in range(40_000)) / 40_000 < 0.05
    with pytest.raises(ValueError):
        bloom_bits_for_fp(1.5)


def test_min_btree_height():
    assert min_btree_height(0, 100) == 1 and min_btree_height(100, 100) == 1
    assert min_btree_height(101, 100) == 2 and min_btree_height(10_100, 100) == 2
    assert min_btree_height(10_101, 100) == 3


def test_predict_levels_shape_matches_lsm():
    for flushes in [1, 3, 4, 7, 16, 23, 64]:
        lsm = LSMTree(memtable_limit=10, fanout=4, block_entries=4)
        for i in range(flushes * 10):
            lsm.put(f"k{i:06d}", "v")
        assert lsm.levels_shape() == predict_levels_shape(flushes, 4)


def test_rebuild_index_tolerant_survives_torn_tail():
    log = HashLogStore()
    log.put("a", "1")
    log.put("b", "2")
    good = dict(log.index)
    log.put("c", "3333333")
    seg = log.segments[0]
    del seg[-4:]                                  # crash in the middle of the last record
    assert rebuild_index_tolerant(log.segments) == good
    del seg[-3:]                                  # cut inside the header of that record
    assert rebuild_index_tolerant(log.segments) == good
    log2 = HashLogStore()
    log2.put("x", "1")
    log2.delete("x")
    assert rebuild_index_tolerant(log2.segments) == {}


def test_lsm_tradeoff_direction():
    rng = np.random.default_rng(0)
    keys = [f"key{int(k):06d}" for k in rng.integers(0, 3000, 12_000)]
    values = [f"value-{i:014d}" for i in range(12_000)]
    rows = lsm_tradeoff([2, 4, 8], keys, values, keys[::10])
    wa = [r[1] for r in rows]
    reads = [r[2] for r in rows]
    assert wa[0] > wa[1] > wa[2]
    assert reads[0] <= reads[2]


# ---------- checksummed log, copy-on-write tree, compaction debt, Z-order, fuzzy trie
def test_checksum_log_recovers_and_skips_torn_record():
    from storage_extras import ChecksumLog
    log = ChecksumLog()
    for i in range(8):
        log.put(f"k{i}", f"value-{i}")
    raw = bytes(log.data)
    state, good, torn = ChecksumLog.recover(raw)
    assert len(state) == 8 and good == len(raw) and not torn
    for cut in (1, 3, 10, 20):                       # cut inside the last record, header or body
        state, good, torn = ChecksumLog.recover(raw[:-cut])
        assert torn and len(state) == 7 and "k7" not in state and good < len(raw) - cut + 1
    flipped = bytearray(raw)
    flipped[-1] ^= 0x01
    assert ChecksumLog.recover(bytes(flipped))[2] and "k7" not in ChecksumLog.recover(bytes(flipped))[0]
    log.put("k0", "newer")
    assert ChecksumLog.recover(bytes(log.data))[0]["k0"] == "newer"


def test_cow_tree_keeps_old_versions_and_matches_dict():
    from storage_extras import EMPTY_TREE, cow_get, cow_height, cow_items, insert_cow
    rnd = random.Random(1)
    root, ref, snapshots = EMPTY_TREE, {}, []
    for i in range(300):
        k = rnd.randrange(120)
        root, written = insert_cow(root, k, i, max_keys=4)
        ref[k] = i
        snapshots.append((root, dict(ref)))
        assert written >= cow_height(root) - 1
    for r, expected in snapshots[::37]:
        assert dict(cow_items(r)) == expected                 # every old root still shows its own version
        assert all(cow_get(r, k) == v for k, v in expected.items())
        assert cow_get(r, 10_000) is None
    keys = [k for k, _ in cow_items(root)]
    assert keys == sorted(set(keys))


def test_compaction_debt_grows_only_when_merging_is_too_slow():
    from storage_extras import compaction_debt
    slow = compaction_debt(100, 100, 800)
    slower_than_write = compaction_debt(100, 50, 800)
    fast = compaction_debt(100, 400, 800)
    assert slow[-1] > 3 * slow[199] // 2 and slower_than_write[-1] > slow[-1]
    assert max(fast[100:]) <= 20 and fast[-1] < slow[-1] / 10
    assert all(b >= a - 3 for a, b in zip(slow, slow[3:]))   # no recovery without more budget


def test_z_order_interleaving_and_box_query_exact():
    import numpy as np
    from storage_extras import box_query_z, z_decode, z_key
    assert z_key((3, 0), 2) == 0b0101 and z_key((0, 3), 2) == 0b1010 and z_key((1, 1), 1) == 0b11
    rg = np.random.default_rng(5)
    for dims in (2, 3):
        for _ in range(20):
            c = tuple(int(x) for x in rg.integers(0, 64, dims))
            assert z_decode(z_key(c, 6), dims, 6) == c
    pts = [tuple(int(x) for x in rg.integers(0, 64, 2)) for _ in range(2000)]
    zs = sorted(z_key(p, 6) for p in pts)
    for _ in range(30):
        a = rg.integers(0, 64, 2)
        b = np.minimum(63, a + rg.integers(0, 20, 2))
        lo, hi = tuple(int(x) for x in a), tuple(int(x) for x in b)
        got, scanned = box_query_z(zs, lo, hi, 6)
        want = [z_key(p, 6) for p in pts if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1]]
        assert sorted(got) == sorted(want) and scanned >= len(got)


def test_fuzzy_trie_matches_brute_force_and_prunes():
    from storage_extras import edit_distance_rows as edit_distance, fuzzy_search, trie_build, trie_count
    rnd = random.Random(2)
    words = sorted({"".join(rnd.choice("abcd") for _ in range(rnd.randint(1, 7))) for _ in range(500)} | {""})
    trie = trie_build(words)
    for _ in range(25):
        q = "".join(rnd.choice("abcd") for _ in range(rnd.randint(0, 7)))
        for k in (0, 1, 2):
            found, visited = fuzzy_search(trie, q, k)
            assert found == {w: edit_distance(w, q) for w in words if edit_distance(w, q) <= k}
    _, visited = fuzzy_search(trie, "abcdabc", 1)
    assert visited < trie_count(trie)


def test_box_query_3d_solution():
    import numpy as np
    from storage_engines_solutions import box_query_3d
    rg = np.random.default_rng(0)
    pts = [tuple(int(x) for x in rg.integers(0, 32, 3)) for _ in range(1500)]
    lo, hi = (5, 5, 5), (15, 20, 12)
    got, scanned = box_query_3d(pts, lo, hi, 5)
    assert got == sorted(p for p in pts if all(a <= x <= b for x, a, b in zip(p, lo, hi)))
    assert scanned >= len(got)

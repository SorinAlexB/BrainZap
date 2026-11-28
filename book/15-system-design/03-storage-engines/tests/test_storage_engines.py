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

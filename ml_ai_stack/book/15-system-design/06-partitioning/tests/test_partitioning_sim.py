import hashlib
import math

import numpy as np
import pytest

from partitioning_sim import (DocumentPartitionedIndex, FixedPartitionCluster, HashRing,
                              RangePartitioner, TermPartitionedIndex, compound_partition,
                              hash_partition, hash_range_partition, hash_split, imbalance,
                              load_counts, moved_fraction, quantile_boundaries,
                              salted_requests, sample_zipf_requests, scatter_gather_top_k,
                              stable_hash, zipf_probabilities)
from partitioning_solutions import (DynamicRangePartitions, RendezvousHash,
                                    hot_partition_load_bound, mod_n_moved_fraction,
                                    top_key_share, weighted_ring)

KEYS = [f"user{i}" for i in range(30_000)]
NODES = [f"n{i}" for i in range(10)]


def test_stable_hash_matches_blake2b_and_is_deterministic():
    want = int.from_bytes(hashlib.blake2b(b"abc", digest_size=8).digest(), "big")
    assert stable_hash("abc") == want
    assert stable_hash("abc") == stable_hash("abc")
    assert 0 <= stable_hash("x", bits=32) < 2**32


def test_range_partitioner_and_scans():
    rp = RangePartitioner([10, 20, 30])
    assert [rp.partition_of(k) for k in [-5, 9, 10, 19, 20, 35]] == [0, 0, 1, 1, 2, 3]
    assert list(rp.partitions_for_range(12, 25)) == [1, 2]
    assert rp.n_partitions == 4
    with pytest.raises(ValueError):
        RangePartitioner([3, 1])


def test_quantile_boundaries_balance_skewed_keys():
    rng = np.random.default_rng(0)
    keys = np.sort(rng.lognormal(0, 1.5, 8000))
    rp = RangePartitioner(quantile_boundaries(keys, 8))
    assert load_counts([rp.partition_of(k) for k in keys], 8) == [1000] * 8


def test_hash_partition_balance_and_range_variant():
    counts = load_counts([hash_partition(i, 8) for i in range(80_000)], 8)
    assert imbalance(counts) < 1.05
    counts = load_counts([hash_range_partition(i, 8) for i in range(80_000)], 8)
    assert imbalance(counts) < 1.05 and min(counts) > 0


def test_compound_key_keeps_one_sensor_together():
    parts = {compound_partition(("s7", t), 8) for t in range(500)}
    assert len(parts) == 1


def test_zipf_top_share_matches_harmonic_number():
    p = zipf_probabilities(10_000, 1.0)
    h = sum(1 / r for r in range(1, 10_001))
    assert p[0] == pytest.approx(1 / h)
    assert p.sum() == pytest.approx(1.0)
    reqs = sample_zipf_requests(100_000, 10_000, 1.0, seed=0)
    assert np.mean(reqs == 0) == pytest.approx(p[0], abs=0.005)


def test_hot_key_splitting_reduces_imbalance_but_not_to_one():
    reqs = sample_zipf_requests(100_000, 10_000, 1.0, seed=0)
    plain = imbalance(load_counts([hash_partition(f"k{k}", 16) for k in reqs], 16))
    salted = imbalance(load_counts([hash_partition(k, 16) for k in salted_requests(reqs, 0, 8, 1)], 16))
    assert salted < plain and salted > 1.1


def test_mod_n_moves_n_over_n_plus_one():
    f = moved_fraction(KEYS, lambda k: hash_partition(k, 10), lambda k: hash_partition(k, 11))
    assert f == pytest.approx(10 / 11, abs=0.01)


def test_ring_moves_about_one_over_n_plus_one_and_only_to_new_node():
    r10, r11 = HashRing(NODES, 100), HashRing(NODES + ["n10"], 100)
    moved = [(r10.node_for(k), r11.node_for(k)) for k in KEYS]
    changed = [(a, b) for a, b in moved if a != b]
    assert len(changed) / len(KEYS) == pytest.approx(1 / 11, abs=0.02)
    assert all(b == "n10" for _, b in changed)


def test_ring_remove_node_only_moves_its_keys():
    ring = HashRing(NODES, 50)
    before = {k: ring.node_for(k) for k in KEYS[:5000]}
    ring.remove_node("n3")
    for k, owner in before.items():
        if owner != "n3":
            assert ring.node_for(k) == owner
        else:
            assert ring.node_for(k) != "n3"
    with pytest.raises(ValueError):
        ring.add_node("n0")


def test_ring_shares_sum_to_one_and_tighten_with_vnodes():
    def spread(v):
        return np.mean([np.std(list(HashRing([f"r{t}-{i}" for i in range(10)], v).shares().values()))
                        for t in range(10)])
    assert sum(HashRing(NODES, 30).shares().values()) == pytest.approx(1.0)
    assert spread(200) < spread(5) / 3
    assert spread(200) * 10 == pytest.approx(1 / math.sqrt(200), rel=0.4)


def test_ring_preference_list_distinct_and_starts_with_owner():
    ring = HashRing(NODES, 30)
    for k in KEYS[:200]:
        pref = ring.preference_list(k, 3)
        assert len(set(pref)) == 3 and pref[0] == ring.node_for(k)
    assert len(ring.preference_list("x", 50)) == 10
    with pytest.raises(LookupError):
        HashRing().node_for("x")


def test_fixed_partitions_move_only_fair_share_to_new_node():
    c = FixedPartitionCluster(1000, NODES)
    before = dict(c.assignment)
    moved = c.add_node("n10")
    assert len(moved) == 1000 // 11
    assert all(before[p] != "n10" and c.assignment[p] == "n10" for p in moved)
    assert sum(c.assignment[p] != before[p] for p in before) == len(moved)
    sizes = c.partitions_per_node().values()
    assert max(sizes) - min(sizes) <= 1
    # keys keep their partition
    assert c.partition_of("user1") == FixedPartitionCluster(1000, NODES).partition_of("user1")


def test_fixed_partitions_remove_node_rebalances():
    c = FixedPartitionCluster(100, NODES)
    moved = c.remove_node("n0")
    assert len(moved) == 10 and "n0" not in c.assignment.values()
    sizes = c.partitions_per_node().values()
    assert max(sizes) - min(sizes) <= 1


def test_secondary_indexes_agree_and_differ_in_cost():
    rng = np.random.default_rng(0)
    docs = {i: {"color": ["red", "blue", "green"][int(rng.integers(3))], "make": f"m{i % 7}"}
            for i in range(600)}
    local, glob = DocumentPartitionedIndex(6), TermPartitionedIndex(6)
    wl = [local.put(i, a) for i, a in docs.items()]
    wg = [glob.put(i, a) for i, a in docs.items()]
    hl, pl = local.query("color", "red")
    hg, pg = glob.query("color", "red")
    truth = {i for i, a in docs.items() if a["color"] == "red"}
    assert hl == hg == truth
    assert pl == 6 and pg == 1
    assert set(wl) == {1} and 1 < np.mean(wg) <= 3


def test_scatter_gather_top_k_is_exact():
    rng = np.random.default_rng(1)
    scores = rng.random(500)
    shards = [[(float(scores[i]), i) for i in range(500) if i % 5 == s] for s in range(5)]
    exact = sorted(((float(s), i) for i, s in enumerate(scores)), reverse=True)[:7]
    assert scatter_gather_top_k(shards, 7) == exact
    assert scatter_gather_top_k([[], []], 3) == []


def test_hash_split_is_stable_and_near_fraction():
    small = {i: hash_split(i, 0.2) for i in range(500)}
    big = {i: hash_split(i, 0.2) for i in range(5000)}
    assert all(small[i] == big[i] for i in small)
    assert sum(v == "test" for v in big.values()) / 5000 == pytest.approx(0.2, abs=0.02)


# ----- solutions -----------------------------------------------------------

def test_solution_mod_n_moved_fraction():
    for a in [2, 5, 10, 17]:
        assert mod_n_moved_fraction(a, a + 1) == pytest.approx(a / (a + 1))
    assert mod_n_moved_fraction(10, 20) == pytest.approx(0.5)
    assert mod_n_moved_fraction(7, 7) == 0.0


def test_solution_hot_key_bound():
    s = top_key_share(10_000, 1.0)
    assert s == pytest.approx(0.1022, abs=1e-4)
    assert hot_partition_load_bound(s, 1) == pytest.approx(1.0)
    # imbalance bound s*P + (1 - s) grows with P
    imb = [hot_partition_load_bound(s, p) * p for p in (4, 16, 64)]
    assert imb == sorted(imb)
    assert imb[1] == pytest.approx(s * 16 + 1 - s)


def test_solution_rendezvous():
    r10 = RendezvousHash(NODES)
    r11 = RendezvousHash(NODES + ["n10"])
    ch = [(r10.node_for(k), r11.node_for(k)) for k in KEYS]
    changed = [(a, b) for a, b in ch if a != b]
    assert len(changed) / len(KEYS) == pytest.approx(1 / 11, abs=0.02)
    assert all(b == "n10" for _, b in changed)
    r = RendezvousHash(NODES)
    owners = {k: r.node_for(k) for k in KEYS[:3000]}
    r.remove_node("n4")
    assert all(r.node_for(k) == o for k, o in owners.items() if o != "n4")
    counts = load_counts([int(r10.node_for(k)[1:]) for k in KEYS], 10)
    assert imbalance(counts) < 1.1


def test_solution_weighted_ring():
    ring = weighted_ring({"small": 1, "medium": 2, "large": 4}, 200)
    sh = ring.shares()
    for name, w in [("small", 1), ("medium", 2), ("large", 4)]:
        assert sh[name] == pytest.approx(w / 7, rel=0.1)
    assert ring.node_for("abc") in sh


def test_solution_dynamic_partitions():
    rng = np.random.default_rng(0)
    dp = DynamicRangePartitions(50)
    keys = rng.random(10_000)
    for k in keys:
        dp.insert(float(k))
    sizes = dp.partition_sizes()
    assert max(sizes) <= 50 and sum(sizes) == 10_000
    assert dp.boundaries() == sorted(dp.boundaries())
    lo, hi = 0.3, 0.35
    assert dp.range_scan(lo, hi) == sorted(float(k) for k in keys if lo <= k <= hi)
    assert 0.6 < np.mean(sizes) / 50 < 0.8

    seq = DynamicRangePartitions(50)
    for i in range(10_000):
        seq.insert(i)
    s2 = seq.partition_sizes()
    assert max(s2) <= 50 and all(25 <= x <= 26 for x in s2[:-1])
    assert seq.range_scan(100, 110) == list(range(100, 111))
    with pytest.raises(ValueError):
        DynamicRangePartitions(1)

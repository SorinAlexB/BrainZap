import itertools
from collections import Counter

import networkx as nx
import pandas as pd

from batch_data import log_lines, make_events, make_users, split
from batch_solutions import (average_per_key, inverted_index, pagerank_mapreduce, top_k_urls_per_country,
                             users_without_events)
from dataflow_mini import Dataset, wordcount_dataflow
from mapreduce_sim import (broadcast_hash_join, partitioned_hash_join, run_job, sort_merge_join, stable_hash,
                           word_count)

LINES = ["the cat sat", "the dog sat", "a cat and a dog", "the end"] * 7


def test_word_count_matches_counter_for_any_split_and_reducer_count():
    expected = Counter(w for l in LINES for w in l.split())
    for n_splits, n_red in itertools.product([1, 3, 7], [1, 2, 5]):
        got, _ = word_count(split(LINES, n_splits), n_reducers=n_red)
        assert got == dict(expected)


def test_combiner_keeps_result_and_cuts_shuffle():
    plain, s1 = word_count(split(LINES, 4))
    comb, s2 = word_count(split(LINES, 4), combine=True)
    assert plain == comb
    assert s2.shuffled < s1.shuffled and s1.shuffled == s1.map_output


def test_reducers_see_sorted_groups_and_stable_hash_is_stable():
    seen = []
    run_job([[3, 1, 2, 3, 1]], lambda x: [(x, x)], lambda k, vs: seen.append((k, list(vs))) or [], n_reducers=1)
    assert seen == [(1, [1, 1]), (2, [2]), (3, [3, 3])]
    assert stable_hash("abc") == stable_hash("abc") and stable_hash(("a", 1)) != stable_hash(("a", 2))


def test_secondary_sort_puts_left_records_first():
    users, events = make_users(30), make_events(300, 30)
    out, _ = sort_merge_join(split(users, 3), split(events, 5), lambda u: u[0], lambda e: e[1])
    assert len(out) == sum(e[1] < 30 for e in events)              # events of unknown users have no match
    assert all(u[0] == e[1] for u, e in out)


def test_three_joins_agree_with_pandas_inner():
    users, events = make_users(50), make_events(600, 50)
    pu = pd.DataFrame(users, columns=["uid", "country"])
    pe = pd.DataFrame(events, columns=["eid", "uid", "url"])
    expected = sorted(pu.merge(pe, on="uid").eid.tolist())
    smj, _ = sort_merge_join(split(users, 2), split(events, 4), lambda u: u[0], lambda e: e[1])
    bhj, st = broadcast_hash_join(split(events, 4), users, lambda e: e[1], lambda u: u[0])
    phj = partitioned_hash_join(users, events, lambda u: u[0], lambda e: e[1], n_buckets=5)
    assert sorted(e[0] for _, e in smj) == expected
    assert sorted(e[0] for e, _ in bhj) == expected
    assert sorted(e[0] for _, e in phj) == expected
    assert st["shuffled"] == 0 and st["broadcast_records"] == 4 * len(users)


def test_left_join_keeps_unmatched_left_rows_and_matches_pandas():
    users, events = make_users(40), make_events(30, 40)
    out, _ = sort_merge_join(split(users, 2), split(events, 3), lambda u: u[0], lambda e: e[1], how="left")
    pu = pd.DataFrame(users, columns=["uid", "country"])
    pe = pd.DataFrame(events, columns=["eid", "uid", "url"])
    merged = pu.merge(pe, on="uid", how="left")
    assert len(out) == len(merged)
    assert sum(e is None for _, e in out) == merged.eid.isna().sum()
    bhj, _ = broadcast_hash_join(split(events, 3), users, lambda e: e[1], lambda u: u[0], how="left")
    assert len(bhj) == len(events)


def test_salting_evens_out_skew_without_changing_the_result():
    users, events = make_users(200), make_events(4000, 200, hot_share=0.4)
    plain, s1 = sort_merge_join(split(users, 2), split(events, 4), lambda u: u[0], lambda e: e[1])
    salted, s2 = sort_merge_join(split(users, 2), split(events, 4), lambda u: u[0], lambda e: e[1], hot_keys={0}, salts=4)
    assert sorted(e[0] for _, e in plain) == sorted(e[0] for _, e in salted)
    assert s1.imbalance > 1.5 and s2.imbalance < 1.3


def test_dataflow_wordcount_matches_and_fuses_narrow_steps():
    ds = wordcount_dataflow(split(LINES, 4))
    assert dict(ds.collect()) == dict(Counter(w for l in LINES for w in l.split()))
    assert ds.stages() == [["source", "flat_map", "map"], ["reduce_by_key"]]


def test_dataflow_combine_reduces_shuffle():
    a = wordcount_dataflow(split(LINES, 4), combine=True)
    b = wordcount_dataflow(split(LINES, 4), combine=False)
    a.collect(), b.collect()
    assert dict(a.collect()) == dict(b.collect())
    assert a.shuffled < b.shuffled


def test_lineage_recomputes_only_the_lost_partition_for_narrow_steps():
    ds = Dataset.from_partitions([[1, 2], [3, 4], [5, 6]]).map(lambda x: x * 10).filter(lambda x: x > 10)
    first = ds.collect()
    before = ds.total_tasks()
    ds.lose_partition(1)
    assert ds.collect() == first
    assert ds.total_tasks() - before == 1          # one fused task for that one partition, not one per operator


def test_lost_data_before_a_shuffle_is_recomputed_from_lineage():
    ds = wordcount_dataflow(split(LINES, 4))
    first = ds.collect()
    assert ds.total_tasks() == 8                   # 4 fused map-stage tasks + 4 reduce tasks
    before = ds.total_tasks()
    ds.lose_partition(2)
    assert ds.collect() == first
    assert ds.total_tasks() - before == 2          # one map-stage task and one reduce task


def test_exercise_inverted_index():
    docs = [[(1, "a b a"), (2, "b c")], [(3, "c a")]]
    assert inverted_index(docs) == {"a": [1, 3], "b": [1, 2], "c": [2, 3]}


def test_exercise_average_needs_a_correct_combiner():
    data = [[("x", 1.0)] * 9, [("x", 11.0)]]                  # true mean = 2.0, mean of the two map-task means = 6.0
    assert abs(average_per_key(data)["x"] - 2.0) < 1e-12
    assert abs(average_per_key(data, correct_combiner=False)["x"] - 6.0) < 1e-12


def test_exercise_users_without_events():
    users, events = make_users(40), make_events(30, 40)
    expected = sorted(set(u for u, _ in users) - set(e[1] for e in events))
    assert users_without_events(split(users, 2), split(events, 3)) == expected and expected


def test_exercise_top_k_matches_pandas():
    users, events = make_users(60), make_events(900, 60)
    got = top_k_urls_per_country(split(users, 2), split(events, 3), k=2)
    pu = pd.DataFrame(users, columns=["uid", "country"])
    pe = pd.DataFrame(events, columns=["eid", "uid", "url"])
    counts = pu.merge(pe, on="uid").groupby(["country", "url"]).size().reset_index(name="n")
    for country, rows in got.items():
        sub = counts[counts.country == country].sort_values(["n", "url"], ascending=[False, True]).head(2)
        assert rows == list(zip(sub.url, sub.n))


def test_exercise_pagerank_matches_networkx():
    g = nx.gnp_random_graph(25, 0.12, seed=3, directed=True)
    ranks = pagerank_mapreduce(list(g.edges), 25)
    ref = nx.pagerank(g, alpha=0.85, tol=1e-12, max_iter=500)
    assert abs(sum(ranks) - 1) < 1e-9
    assert max(abs(ranks[v] - ref[v]) for v in range(25)) < 1e-6


def test_log_lines_shape():
    lines = log_lines(make_events(50, 5))
    assert len(lines) == 50 and all(len(l.split()) == 3 for l in lines)
    assert split([], 3) == [[]] and sum(map(len, split(list(range(10)), 3))) == 10


# ---------- distributed file system, fault arithmetic, Pregel, merge join
def test_replication_survives_any_two_failures_and_xor_repairs_one():
    from dfs_sim import (count_fatal_failure_sets, make_stripe, place_replicas, recover_stripe, split_file,
                         unreadable_blocks, xor_blocks)
    nodes = [f"n{i}" for i in range(6)]
    for seed in range(5):
        pl = place_replicas(20, nodes, 3, seed)
        assert all(len(w) == 3 for w in pl.values())
        assert count_fatal_failure_sets(pl, nodes, 2)[0] == 0
        assert count_fatal_failure_sets(pl, nodes, 3)[0] > 0
    data = bytes((i * 37) % 251 for i in range(1000))
    blocks = split_file(data, 100)
    stripe = make_stripe(blocks[:4])
    for lost in range(5):
        broken = list(stripe)
        broken[lost] = None
        assert recover_stripe(broken) == stripe
    broken = list(stripe); broken[0] = broken[1] = None
    import pytest
    with pytest.raises(ValueError):
        recover_stripe(broken)
    assert b"".join(blocks)[:1000] == data and xor_blocks([blocks[0], blocks[0]]) == bytes(100)


def test_locality_scheduler_beats_blind_one_and_counts_add_up():
    from dfs_sim import place_replicas, schedule_map_tasks
    nodes = [f"n{i}" for i in range(6)]
    pl = place_replicas(12, nodes, 3, 0)
    aware = [schedule_map_tasks(pl, nodes, 2, True, s) for s in range(20)]
    blind = [schedule_map_tasks(pl, nodes, 2, False, s) for s in range(20)]
    assert all(a["local"] + a["remote"] == 12 for a in aware + blind)
    assert sum(a["local"] for a in aware) > sum(b["local"] for b in blind) + 20


def test_fault_arithmetic_matches_formula_and_simulation():
    from dfs_sim import expected_task_runs, simulate_attempts, survival_probability
    p = 0.05 / 6
    assert abs(survival_probability(p, 100) - 0.433) < 0.001
    assert abs(survival_probability(0.0, 50) - 1.0) < 1e-12
    assert abs(simulate_attempts(p, 100, True, 3000, 1) - expected_task_runs(p, 100, True)) < 0.5
    retry, restart = expected_task_runs(p, 100, True), expected_task_runs(p, 100, False)
    assert restart > 2 * retry * 0.99
    assert simulate_attempts(p, 100, False, 3000, 1) > 1.4 * retry


def test_sssp_exact_and_pagerank_close_and_recovery_same():
    import math
    import random
    import networkx as nx
    from pregel_sim import pagerank_program, pregel, sssp_program
    for seed in range(5):
        rng = random.Random(seed)
        g = nx.gnp_random_graph(30, 0.1, seed=seed, directed=True)
        for u, v in g.edges:
            g[u][v]["weight"] = rng.randint(1, 9)
        c, i = sssp_program(0)
        dist, stats = pregel(g, c, i, 100)
        ref = nx.single_source_dijkstra_path_length(g, 0)
        assert all(dist[v] == ref[v] for v in ref) and all(dist[v] == math.inf for v in g if v not in ref)
        assert stats["messages"][-1] == 0
        again, st2 = pregel(g, c, i, 100, checkpoint_every=2, fail_at=3)
        assert again == dist and st2["messages"] == stats["messages"]
    h = nx.gnp_random_graph(40, 0.1, seed=3, directed=True)
    for v in h:
        if h.out_degree(v) == 0:
            h.add_edge(v, (v + 1) % 40)
    pc, pi = pagerank_program(40, 0.85, 200)
    ranks, pst = pregel(h, pc, pi, 300)
    ref = nx.pagerank(h, alpha=0.85, tol=1e-12, max_iter=1000)
    assert max(abs(ranks[v] - ref[v]) for v in h) < 1e-6
    assert set(pst["messages"][:200]) == {h.number_of_edges()}


def test_map_side_merge_join_matches_pandas_with_duplicates():
    import pandas as pd
    from mapreduce_sim import map_side_merge_join
    users = make_users(80, seed=3)
    events = make_events(1500, 100, seed=4)
    rows = map_side_merge_join(users, events, lambda u: u[0], lambda e: e[1], 5)
    exp = pd.DataFrame(users, columns=["u", "c"]).merge(pd.DataFrame(events, columns=["e", "u", "url"]), on="u")
    assert sorted(e[0] for _, e in rows) == sorted(exp.e)
    dup_left = [(1, "a"), (1, "b"), (2, "c")]
    dup_right = [(10, 1), (11, 1), (12, 3)]
    assert len(map_side_merge_join(dup_left, dup_right, lambda x: x[0], lambda y: y[1], 2)) == 4


def test_pregel_components_solution():
    import networkx as nx
    from batch_solutions import pregel_components
    g = nx.gnp_random_graph(40, 0.04, seed=2, directed=True)
    labels = pregel_components(g)
    for comp in nx.weakly_connected_components(g):
        assert {labels[v] for v in comp} == {min(comp)}

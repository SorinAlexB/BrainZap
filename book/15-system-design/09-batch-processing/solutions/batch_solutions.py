"""Reference solutions for the chapter 15.9 exercises.

Exercise 1 (written part). The mapper emits (word, doc_id) for every word of a
document; the reducer sorts and deduplicates the doc ids. This is how the first
version of Google's web index was described as being built with MapReduce.

Exercise 2 (written part). A combiner runs on part of the data, so its output is
fed back into the reducer. An average of averages weights every map task equally
whatever its size. Combine (sum, count) pairs instead, which is associative, and
divide once in the reducer.

Exercise 3 (written part). The left outer join keeps rows of the left side with
no match. The reducer must therefore see the left side even when no right record
arrives for that key, which the sort-merge join does.

Exercise 4 (written part). Two jobs after the join: the first counts (country,
url) pairs, the second groups by country and keeps the k largest counts. Ties are
broken by url so that the answer is deterministic.

Exercise 5 (written part). One MapReduce job per PageRank iteration: each node
sends rank/out-degree to its neighbours, reducers sum the incoming shares. The
mass of nodes without out-links is a global quantity; here the driver computes it
(Hadoop would use a counter or an extra job).
"""
from __future__ import annotations

from collections import defaultdict

from mapreduce_sim import run_job, sort_merge_join


def inverted_index(doc_splits: list[list[tuple[int, str]]]) -> dict[str, list[int]]:
    """doc_splits: input splits of (doc_id, text). Returns word -> sorted list of doc ids."""
    out, _ = run_job(
        doc_splits,
        mapper=lambda doc: ((w, doc[0]) for w in doc[1].split()),
        reducer=lambda w, ids: [(w, sorted(set(ids)))])
    return dict(out)


def average_per_key(splits: list[list[tuple[str, float]]], correct_combiner: bool = True) -> dict[str, float]:
    """Mean value per key. With correct_combiner=False the combiner averages averages (wrong)."""
    if correct_combiner:
        out, _ = run_job(
            splits, mapper=lambda kv: [(kv[0], (kv[1], 1))],
            reducer=lambda k, vals: [(k, (lambda s, c: s / c)(*map(sum, zip(*vals))))],
            combiner=lambda k, vals: [tuple(map(sum, zip(*vals)))])
    else:
        out, _ = run_job(
            splits, mapper=lambda kv: [(kv[0], kv[1])],
            reducer=lambda k, vals: [(k, _mean(list(vals)))],
            combiner=lambda k, vals: [_mean(vals)])
    return dict(out)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def users_without_events(users: list[list[tuple[int, str]]], events: list[list[tuple[int, int, str]]]) -> list[int]:
    """Ids of users that have no event, by a left outer sort-merge join."""
    pairs, _ = sort_merge_join(users, events, lambda u: u[0], lambda e: e[1], how="left")
    return sorted(u[0] for u, e in pairs if e is None)


def top_k_urls_per_country(users: list[list[tuple[int, str]]], events: list[list[tuple[int, int, str]]],
                           k: int = 2) -> dict[str, list[tuple[str, int]]]:
    """Join events to users, count (country, url), keep the k most visited urls per country."""
    pairs, _ = sort_merge_join(users, events, lambda u: u[0], lambda e: e[1], how="inner")
    joined = [[((u[1], e[2]), 1) for u, e in pairs]]
    counts, _ = run_job(joined, mapper=lambda kv: [kv], reducer=lambda key, ones: [(key, sum(ones))])
    top, _ = run_job(
        [counts], mapper=lambda kv: [(kv[0][0], (kv[0][1], kv[1]))],
        reducer=lambda country, vals: [(country, sorted(vals, key=lambda uv: (-uv[1], uv[0]))[:k])])
    return dict(top)


def pagerank_mapreduce(edges: list[tuple[int, int]], n_nodes: int, damping: float = 0.85, iterations: int = 80) -> list[float]:
    """PageRank with one MapReduce job per iteration. Returns the rank vector (sums to 1)."""
    out_links: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        out_links[a].append(b)
    ranks = [1.0 / n_nodes] * n_nodes
    for _ in range(iterations):
        dangling = sum(ranks[v] for v in range(n_nodes) if not out_links[v])
        records = [[(v, ranks[v], out_links[v]) for v in range(n_nodes)]]

        def mapper(rec):
            v, r, outs = rec
            yield v, 0.0                                   # keep every node alive
            for w in outs:
                yield w, r / len(outs)

        base = (1 - damping) / n_nodes + damping * dangling / n_nodes
        out, _ = run_job(records, mapper, lambda v, shares: [(v, base + damping * sum(shares))])
        ranks = [0.0] * n_nodes
        for v, r in out:
            ranks[v] = r
    return ranks


# Exercise 6 (written part). Each vertex starts with its own id as its label and tells its neighbours; a vertex
# that sees a smaller label adopts it, forwards it, and halts. Labels only decrease, so the run ends, and
# each connected component ends up with the smallest vertex id in it.
def pregel_components(g) -> dict:
    """Weakly connected components by label propagation. Returns {vertex: smallest id in its component}."""
    from pregel_sim import pregel
    import networkx as nx
    und = nx.DiGraph()
    und.add_nodes_from(g)
    for u, v in g.edges:
        und.add_edge(u, v)
        und.add_edge(v, u)

    def compute(v, label, msgs, superstep, graph):
        best = min([label] + msgs)
        if best < label or superstep == 0:
            return best, [(w, best) for w in graph.successors(v)], True
        return best, [], True

    states, _ = pregel(und, compute, lambda v: v, max_supersteps=1000)
    return states

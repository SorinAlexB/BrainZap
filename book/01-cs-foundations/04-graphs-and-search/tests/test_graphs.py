import random

import networkx as nx
import numpy as np
import pytest

from graphs_scratch import (bfs, connected_components, dfs_order, dijkstra, make_graph,
                            path_to, topological_sort)
from graphs_solutions import (bellman_ford, bipartite_coloring, dijkstra_unchecked,
                              has_cycle, maze_distance, to_matrix)


def random_graph(n, p, seed, directed=False, weighted=False, low=1, high=10):
    rng = random.Random(seed)
    edges = []
    for u in range(n):
        for v in range(n):
            if u != v and (directed or u < v) and rng.random() < p:
                edges.append((u, v, rng.randint(low, high)) if weighted else (u, v))
    g = make_graph(edges, directed=directed)
    for u in range(n):
        g.setdefault(u, {})
    G = (nx.DiGraph if directed else nx.Graph)()
    G.add_nodes_from(range(n))
    if weighted:
        G.add_weighted_edges_from(edges)
    else:
        G.add_edges_from(edges)
    return g, G


@pytest.mark.parametrize("seed", range(5))
def test_bfs_matches_networkx(seed):
    g, G = random_graph(40, 0.07, seed)
    dist, parent = bfs(g, 0)
    assert dist == nx.single_source_shortest_path_length(G, 0)
    for v in dist:
        p = path_to(parent, v)
        assert p[0] == 0 and p[-1] == v and len(p) == dist[v] + 1
        assert all(b in g[a] for a, b in zip(p, p[1:]))


def test_dfs_visits_exactly_the_component():
    g, G = random_graph(50, 0.04, 11)
    order = dfs_order(g, 0)
    assert len(order) == len(set(order))
    assert set(order) == nx.node_connected_component(G, 0)


def test_dfs_order_is_the_recursive_preorder():
    for seed in range(5):
        g, _ = random_graph(30, 0.08, seed)
        seen, expected = set(), []

        def visit(u):
            seen.add(u)
            expected.append(u)
            for v in g[u]:
                if v not in seen:
                    visit(v)

        visit(0)
        assert dfs_order(g, 0) == expected


def test_components_match_networkx():
    g, G = random_graph(60, 0.03, 3)
    ours = sorted(sorted(c) for c in connected_components(g))
    assert ours == sorted(sorted(c) for c in nx.connected_components(G))


@pytest.mark.parametrize("seed", range(5))
def test_dijkstra_matches_networkx(seed):
    g, G = random_graph(40, 0.1, seed, weighted=True)
    dist, parent = dijkstra(g, 0)
    assert dist == nx.single_source_dijkstra_path_length(G, 0)
    for v in dist:
        p = path_to(parent, v)
        assert sum(g[a][b] for a, b in zip(p, p[1:])) == dist[v]


def test_dijkstra_rejects_negative():
    g = make_graph([("s", "a", 1), ("a", "b", -1)], directed=True)
    with pytest.raises(ValueError):
        dijkstra(g, "s")


def test_topological_sort_property_and_cycle():
    rng = random.Random(0)
    # random DAG: edges only from lower to higher index, nodes shuffled
    nodes = list(range(30))
    rng.shuffle(nodes)
    edges = [(nodes[i], nodes[j]) for i in range(30) for j in range(i + 1, 30) if rng.random() < 0.1]
    g = make_graph(edges, directed=True)
    order = topological_sort(g)
    pos = {u: i for i, u in enumerate(order)}
    assert all(pos[u] < pos[v] for u, v in edges)
    g[order[-1]][order[0]] = 1
    with pytest.raises(ValueError):
        topological_sort(g)


def test_to_matrix():
    g, G = random_graph(15, 0.3, 2)
    nodes = list(range(15))
    m = to_matrix(g, nodes)
    assert np.array_equal(m, m.T)
    assert np.array_equal(m, nx.to_numpy_array(G, nodelist=nodes))
    assert m.sum(axis=1).tolist() == [G.degree(u) for u in nodes]


def test_maze_distance():
    maze = ["S.#.....",
            ".##.###.",
            "....#..E",
            "#.#...#."]
    assert maze_distance(maze) == 11
    assert maze_distance(["S#E"]) == -1
    assert maze_distance(["SE"]) == 1
    assert maze_distance(["S"]) == -1
    with pytest.raises(ValueError):
        maze_distance(["..E"])


def test_has_cycle():
    for seed in range(20):
        g, _ = random_graph(12, 0.12, seed, directed=True)
        try:
            topological_sort(g)
            acyclic = True
        except ValueError:
            acyclic = False
        assert has_cycle(g) == (not acyclic)
    long_path = make_graph([(i, i + 1) for i in range(10_000)], directed=True)
    assert not has_cycle(long_path)
    long_path[10_000][0] = 1
    assert has_cycle(long_path)


def test_bipartite():
    even_cycle = make_graph([(i, (i + 1) % 6) for i in range(6)])
    odd_cycle = make_graph([(i, (i + 1) % 5) for i in range(5)])
    col = bipartite_coloring(even_cycle)
    assert col is not None and all(col[u] != col[v] for u in even_cycle for v in even_cycle[u])
    assert bipartite_coloring(odd_cycle) is None
    for seed in range(10):
        g, G = random_graph(15, 0.15, seed)
        assert (bipartite_coloring(g) is not None) == nx.is_bipartite(G)


def test_negative_weights():
    g = make_graph([("s", "a", 1), ("s", "b", 2), ("b", "a", -2)], directed=True)
    assert dijkstra_unchecked(g, "s")["a"] == 1          # wrong
    assert bellman_ford(g, "s")["a"] == 0                # right
    for seed in range(5):
        g, G = random_graph(20, 0.15, seed, directed=True, weighted=True, low=-2, high=10)
        try:
            ref = nx.single_source_bellman_ford_path_length(G, 0)
        except nx.NetworkXUnbounded:
            with pytest.raises(ValueError):
                bellman_ford(g, 0)
            continue
        assert bellman_ford(g, 0) == ref
    cyc = make_graph([(0, 1, 1), (1, 2, -3), (2, 1, 1)], directed=True)
    with pytest.raises(ValueError):
        bellman_ford(cyc, 0)

"""Graph algorithms from scratch for chapter 1.4.

A graph is a dict mapping each node to a dict {neighbour: edge weight}.
Unweighted graphs simply use weight 1.
"""
from __future__ import annotations

import heapq
from collections import deque
from typing import Hashable, Iterable

Node = Hashable
Graph = dict[Node, dict[Node, float]]


def make_graph(edges: Iterable[tuple], directed: bool = False) -> Graph:
    """Build an adjacency dict from (u, v) or (u, v, weight) tuples."""
    g: Graph = {}
    for e in edges:
        u, v = e[0], e[1]
        w = e[2] if len(e) > 2 else 1
        g.setdefault(u, {})[v] = w
        g.setdefault(v, {})
        if not directed:
            g[v][u] = w
    return g


def bfs(g: Graph, source: Node) -> tuple[dict[Node, int], dict[Node, Node | None]]:
    """Breadth-first search. Returns (hops from source, parent in the BFS tree)."""
    dist: dict[Node, int] = {source: 0}
    parent: dict[Node, Node | None] = {source: None}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in g[u]:
            if v not in dist:              # first time seen = shortest hop count
                dist[v] = dist[u] + 1
                parent[v] = u
                queue.append(v)
    return dist, parent


def path_to(parent: dict[Node, Node | None], target: Node) -> list[Node]:
    """Follow parent pointers back from target; [] if target was not reached."""
    if target not in parent:
        return []
    path = [target]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def dfs_order(g: Graph, source: Node) -> list[Node]:
    """Depth-first preorder with an explicit stack (neighbours visited in insertion order)."""
    seen: set[Node] = set()
    order: list[Node] = []
    stack = [source]
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        order.append(u)
        # push in reverse so the first-listed neighbour is explored first
        for v in reversed(list(g[u])):
            if v not in seen:
                stack.append(v)
    return order


def connected_components(g: Graph) -> list[set[Node]]:
    """Components of an undirected graph, found by repeated BFS."""
    seen: set[Node] = set()
    comps = []
    for s in g:
        if s not in seen:
            reached = set(bfs(g, s)[0])
            seen |= reached
            comps.append(reached)
    return comps


def topological_sort(g: Graph) -> list[Node]:
    """Kahn's algorithm for a directed graph. Raises ValueError on a cycle."""
    indeg = {u: 0 for u in g}
    for u in g:
        for v in g[u]:
            indeg[v] += 1
    ready = deque(u for u in g if indeg[u] == 0)
    order = []
    while ready:
        u = ready.popleft()
        order.append(u)
        for v in g[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    if len(order) != len(g):
        raise ValueError("graph has a cycle; no topological order exists")
    return order


def dijkstra(g: Graph, source: Node) -> tuple[dict[Node, float], dict[Node, Node | None]]:
    """Shortest weighted distances from source. Weights must be >= 0.

    Uses a binary heap with lazy deletion: O((V + E) log V).
    """
    dist: dict[Node, float] = {source: 0}
    parent: dict[Node, Node | None] = {source: None}
    done: set[Node] = set()
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue                       # a stale, longer entry for u
        done.add(u)
        for v, w in g[u].items():
            if w < 0:
                raise ValueError("Dijkstra needs non-negative weights")
            nd = d + w
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, parent

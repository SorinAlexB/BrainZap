"""Reference solutions for the chapter 1.4 exercises.

Exercise 5(a) (written). Edges: s->a weight 1, s->b weight 2, b->a weight -2.
Dijkstra pops s (0), relaxes a to 1 and b to 2, then pops a (1) and declares it
final. Later it pops b (2) and finds s->b->a = 0 < 1, but a was already settled,
so a textbook Dijkstra (one that never revisits settled vertices) reports
dist[a] = 1 while the truth is 0. The failing step is "the smallest tentative
distance is final", which relies on every edge weight being >= 0.
`dijkstra_unchecked` below reproduces this.
"""
from __future__ import annotations

import heapq
from collections import deque
from typing import Hashable

import numpy as np

Node = Hashable
Graph = dict[Node, dict[Node, float]]


def to_matrix(g: Graph, nodes: list[Node]) -> np.ndarray:
    """Dense adjacency matrix with rows and columns in the order of `nodes`."""
    idx = {n: i for i, n in enumerate(nodes)}
    m = np.zeros((len(nodes), len(nodes)))
    for u, nbrs in g.items():
        for v, w in nbrs.items():
            m[idx[u], idx[v]] = w
    return m


def maze_distance(maze: list[str]) -> int:
    """Fewest up/down/left/right moves from S to E, or -1. BFS on an implicit grid graph."""
    rows, cols = len(maze), len(maze[0]) if maze else 0
    start = next(((r, c) for r in range(rows) for c in range(cols) if maze[r][c] == "S"), None)
    if start is None:
        raise ValueError("maze has no S")
    dist = {start: 0}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        if maze[r][c] == "E":
            return dist[(r, c)]
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and maze[nr][nc] != "#" and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                queue.append((nr, nc))
    return -1


def has_cycle(g: Graph) -> bool:
    """Directed cycle detection by iterative three-colour DFS."""
    WHITE, GREY, BLACK = 0, 1, 2
    colour = {u: WHITE for u in g}
    for s in g:
        if colour[s] != WHITE:
            continue
        colour[s] = GREY
        stack = [(s, iter(g[s]))]           # (vertex, iterator over its remaining neighbours)
        while stack:
            u, nbrs = stack[-1]
            for v in nbrs:
                if colour[v] == GREY:
                    return True              # edge back into the current path
                if colour[v] == WHITE:
                    colour[v] = GREY
                    stack.append((v, iter(g[v])))
                    break
            else:                            # no neighbours left: u is finished
                colour[u] = BLACK
                stack.pop()
    return False


def bipartite_coloring(g: Graph) -> dict[Node, int] | None:
    """Two-colouring by BFS, or None if some edge joins two same-coloured vertices."""
    colour: dict[Node, int] = {}
    for s in g:
        if s in colour:
            continue
        colour[s] = 0
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in g[u]:
                if v not in colour:
                    colour[v] = 1 - colour[u]
                    queue.append(v)
                elif colour[v] == colour[u]:
                    return None
    return colour


def dijkstra_unchecked(g: Graph, source: Node) -> dict[Node, float]:
    """Textbook Dijkstra that never updates settled vertices (wrong with negative edges)."""
    dist = {source: 0.0}
    done: set[Node] = set()
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        for v, w in g[u].items():
            if v not in done and (v not in dist or d + w < dist[v]):
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return dist


def bellman_ford(g: Graph, source: Node) -> dict[Node, float]:
    """Shortest distances allowing negative edges; ValueError on a reachable negative cycle."""
    dist: dict[Node, float] = {u: float("inf") for u in g}
    dist[source] = 0.0
    edges = [(u, v, w) for u in g for v, w in g[u].items()]
    for _ in range(len(g) - 1):
        changed = False
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            break
    for u, v, w in edges:
        if dist[u] + w < dist[v]:
            raise ValueError("negative cycle reachable from source")
    return {u: d for u, d in dist.items() if d != float("inf")}

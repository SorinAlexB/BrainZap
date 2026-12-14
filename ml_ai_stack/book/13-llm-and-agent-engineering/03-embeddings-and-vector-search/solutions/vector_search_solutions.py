"""Reference solutions for the chapter 13.3 exercises.

Exercise 2 (by hand). N = 24. A term in 1 document: idf = ln(25/2) + 1 = 3.526.
A term in all 24 documents: idf = ln(25/25) + 1 = 1.0. So a rare term weighs
about 3.5 times as much as a word that appears everywhere; the "+ 1" keeps
ubiquitous words from vanishing entirely, and the "1 +" inside the log acts as
if one extra document contained every term, which avoids division by zero.
"""
from __future__ import annotations

import heapq
import math
import time

import numpy as np

from vector_search import brute_force_search, recall_at_k


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors (0.0 if either is all zeros)."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na == 0 or nb == 0 else float(a @ b / (na * nb))


def rank_by(query: np.ndarray, base: np.ndarray, metric: str) -> list[int]:
    """Indices of `base` from most to least similar under 'dot', 'cosine' or 'l2'."""
    if metric == "dot":
        scores = base @ query
    elif metric == "cosine":
        scores = np.array([cosine(query, b) for b in base])
    elif metric == "l2":
        scores = -np.linalg.norm(base - query, axis=1)
    else:
        raise ValueError(metric)
    return list(np.argsort(-scores, kind="stable"))


def idf_by_hand(n_docs: int, df: int) -> float:
    """Smoothed idf, as in TfidfEmbedder."""
    return math.log((1 + n_docs) / (1 + df)) + 1


def ivf_curve(ivf, queries, exact, nprobes, k: int = 10) -> list[dict]:
    """Recall@k, fraction scanned and wall time per query for each nprobe."""
    rows = []
    n = len(ivf.base)
    for nprobe in nprobes:
        t0 = time.perf_counter()
        res = [ivf.search(q, k=k, nprobe=nprobe) for q in queries]
        dt = (time.perf_counter() - t0) / len(queries)
        rows.append({"nprobe": nprobe, "recall": recall_at_k([r[0] for r in res], exact),
                     "scanned": float(np.mean([r[1] for r in res]) / n), "seconds_per_query": dt})
    return rows


def smallest_nprobe(ivf, queries, exact, target: float, k: int = 10) -> int | None:
    """Smallest nprobe (powers of two up to nlist, then nlist) reaching recall >= target."""
    candidates = sorted({min(2 ** i, ivf.nlist) for i in range(int(math.log2(ivf.nlist)) + 2)})
    for nprobe in candidates:
        res = [ivf.search(q, k=k, nprobe=nprobe)[0] for q in queries]
        if recall_at_k(res, exact) >= target:
            return nprobe
    return None


def build_knn_graph(base: np.ndarray, m: int) -> list[list[int]]:
    """Each node linked to its m most similar other nodes. On clustered data this
    graph falls apart into islands, one per cluster, so greedy search gets stuck."""
    sims = base @ base.T
    np.fill_diagonal(sims, -np.inf)
    return [list(map(int, row)) for row in np.argsort(-sims, axis=1, kind="stable")[:, :m]]


def build_nsw_graph(base: np.ndarray, m: int) -> list[list[int]]:
    """Navigable small world graph: insert nodes in order, link each new node to
    its m most similar already-inserted nodes, in both directions.

    Nodes inserted early link to whatever was there, which is often far away:
    these long links let a greedy search cross between clusters. HNSW keeps the
    idea and adds sparser upper layers plus a neighbour-selection heuristic.
    """
    n = len(base)
    graph: list[list[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        sims = base[:i] @ base[i]
        for j in np.argsort(-sims, kind="stable")[:m]:
            graph[i].append(int(j))
            graph[int(j)].append(i)
    return graph


def graph_search(graph, base: np.ndarray, query: np.ndarray, k: int,
                 ef: int, entry: int = 0) -> tuple[list[int], int]:
    """Best-first beam search on a neighbour graph (the bottom layer of HNSW).

    Keeps the ef best nodes found so far; repeatedly expands the best unexpanded
    candidate until no candidate can improve the result list.
    Returns (top-k ids, number of similarity computations).
    """
    ef = max(ef, k)
    sim = lambda i: float(base[i] @ query)
    visited = {entry}
    s0 = sim(entry)
    n_comp = 1
    candidates = [(-s0, entry)]      # max-heap by similarity
    best = [(s0, entry)]             # min-heap of the ef best
    while candidates:
        neg_s, node = heapq.heappop(candidates)
        if -neg_s < best[0][0] and len(best) >= ef:
            break
        for nb in graph[node]:
            nb = int(nb)
            if nb in visited:
                continue
            visited.add(nb)
            s = sim(nb)
            n_comp += 1
            if len(best) < ef or s > best[0][0]:
                heapq.heappush(candidates, (-s, nb))
                heapq.heappush(best, (s, nb))
                if len(best) > ef:
                    heapq.heappop(best)
    top = sorted(best, key=lambda t: (-t[0], t[1]))[:k]
    return [i for _, i in top], n_comp


def graph_recall(base, queries, k: int, m: int, ef: int, kind: str = "nsw") -> tuple[float, float]:
    """(recall@k against brute force, mean fraction of nodes compared) for a graph index."""
    graph = build_nsw_graph(base, m) if kind == "nsw" else build_knn_graph(base, m)
    exact = brute_force_search(queries, base, k)
    res = [graph_search(graph, base, q, k, ef) for q in queries]
    return recall_at_k([r[0] for r in res], exact), float(np.mean([r[1] for r in res]) / len(base))

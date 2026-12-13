"""Three more approximate-nearest-neighbour ideas for chapter 13.3: random-hyperplane LSH, a navigable small-world graph
(one layer, then two layers as in HNSW) and product quantization with asymmetric distances. All score by inner product on
unit vectors, like the IVF index in vector_search.py, and report how many vectors they touched."""
from __future__ import annotations

import heapq
import math

import numpy as np

from vector_search import kmeans


# ------------------------------------------------------------------ LSH

class HyperplaneLSH:
    """`tables` hash tables, each keyed by the signs of `bits` random projections. Two unit vectors at angle theta agree on
    one bit with probability 1 - theta/pi, so near vectors share a bucket in some table with a high chance."""

    def __init__(self, dim: int, bits: int, tables: int, seed: int = 0) -> None:
        self.planes = np.random.default_rng(seed).normal(size=(tables, bits, dim))
        self.tables: list[dict[int, list[int]]] = [dict() for _ in range(tables)]
        self.base: np.ndarray | None = None

    def _keys(self, X: np.ndarray) -> np.ndarray:
        signs = (np.einsum("tbd,nd->ntb", self.planes, np.atleast_2d(X)) > 0).astype(np.int64)
        return signs @ (1 << np.arange(signs.shape[2]))

    def build(self, base: np.ndarray) -> "HyperplaneLSH":
        self.base = base
        keys = self._keys(base)
        for t in range(keys.shape[1]):
            for i, k in enumerate(keys[:, t]):
                self.tables[t].setdefault(int(k), []).append(i)
        return self

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, int]:
        keys = self._keys(query)[0]
        cand = sorted({i for t, key in enumerate(keys) for i in self.tables[t].get(int(key), [])})
        if not cand:
            return np.array([], dtype=int), 0
        ids = np.array(cand)
        top = np.argsort(-(self.base[ids] @ query), kind="stable")[:k]
        return ids[top], len(ids)


def collision_probability(theta: float) -> float:
    """P(two random hyperplanes put vectors at angle theta on the same side)."""
    return 1.0 - theta / math.pi


# ------------------------------------------------------------------ navigable small-world graph

def knn_graph(X: np.ndarray, m: int, block: int = 2000) -> np.ndarray:
    """The m nearest other points (by inner product) of every row, via blocked matrix products. Real HNSW builds its graph
    by inserting points one at a time, which avoids this quadratic step; the resulting structure is the same kind of graph."""
    out = np.zeros((len(X), m), dtype=np.int64)
    for s in range(0, len(X), block):
        sc = X[s:s + block] @ X.T
        sc[np.arange(sc.shape[0]), np.arange(s, s + sc.shape[0])] = -np.inf
        out[s:s + block] = np.argpartition(-sc, m, axis=1)[:, :m]
    return out


def beam_search(base: np.ndarray, graph: np.ndarray, query: np.ndarray, entry: list[int], ef: int) -> tuple[list[tuple[float, int]], int]:
    """Greedy best-first search on a neighbour graph keeping the `ef` best nodes found. Returns the nodes sorted by score
    (best first) and the number of vectors whose score was computed."""
    seen = set(entry)
    scored = 0
    cands: list[tuple[float, int]] = []          # max-heap on score (negated)
    best: list[tuple[float, int]] = []           # min-heap on score: the ef best so far
    for e in entry:
        s = float(base[e] @ query); scored += 1
        heapq.heappush(cands, (-s, e)); heapq.heappush(best, (s, e))
    while cands:
        neg, node = heapq.heappop(cands)
        if len(best) >= ef and -neg < best[0][0]:
            break
        for nb in graph[node]:
            nb = int(nb)
            if nb in seen:
                continue
            seen.add(nb)
            s = float(base[nb] @ query); scored += 1
            if len(best) < ef or s > best[0][0]:
                heapq.heappush(cands, (-s, nb)); heapq.heappush(best, (s, nb))
                if len(best) > ef:
                    heapq.heappop(best)
    return sorted(best, reverse=True), scored


class SmallWorldIndex:
    """One layer: every node is linked to its `m` nearest neighbours and the search starts from a random entry point.
    With `upper_fraction` > 0 a random subset gets its own graph (a second layer): the search first walks that sparse graph
    to land near the query, then continues on the full graph from there, which is the hierarchy of HNSW with two levels."""

    def __init__(self, m: int = 12, upper_fraction: float = 0.0, seed: int = 0) -> None:
        self.m, self.upper_fraction, self.seed = m, upper_fraction, seed

    def build(self, base: np.ndarray) -> "SmallWorldIndex":
        self.base = base
        self.graph = knn_graph(base, self.m)
        rng = np.random.default_rng(self.seed)
        self.upper_ids = None
        if self.upper_fraction > 0:
            self.upper_ids = np.sort(rng.choice(len(base), size=max(self.m + 2, int(self.upper_fraction * len(base))), replace=False))
            self.upper_graph = knn_graph(base[self.upper_ids], self.m)
        self._rng = rng
        return self

    def search(self, query: np.ndarray, k: int, ef: int = 32) -> tuple[np.ndarray, int]:
        scored = 0
        if self.upper_ids is not None:
            entry_u = [int(self._rng.integers(len(self.upper_ids)))]
            found, c = beam_search(self.base[self.upper_ids], self.upper_graph, query, entry_u, ef=1)
            scored += c
            entry = [int(self.upper_ids[found[0][1]])]
        else:
            entry = [int(self._rng.integers(len(self.base)))]
        best, c = beam_search(self.base, self.graph, query, entry, ef=max(ef, k))
        return np.array([i for _, i in best[:k]]), scored + c


# ------------------------------------------------------------------ product quantization

class ProductQuantizer:
    """Split each vector into `m` sub-vectors and replace each with the index of the nearest of `ks` centroids learnt by
    k-means for that sub-space: m bytes per vector when ks <= 256."""

    def __init__(self, m: int = 8, ks: int = 256, seed: int = 0) -> None:
        self.m, self.ks, self.seed = m, ks, seed

    def fit(self, X: np.ndarray, iters: int = 8) -> "ProductQuantizer":
        d = X.shape[1] // self.m
        self.d = d
        self.codebooks = [kmeans(X[:, j * d:(j + 1) * d], self.ks, iters=iters, seed=self.seed + j)[0] for j in range(self.m)]
        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        d = self.d
        codes = np.zeros((len(X), self.m), dtype=np.uint8 if self.ks <= 256 else np.uint16)
        for j, cb in enumerate(self.codebooks):
            sub = X[:, j * d:(j + 1) * d]
            codes[:, j] = (-2 * sub @ cb.T + (cb ** 2).sum(1)).argmin(1)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return np.hstack([self.codebooks[j][codes[:, j]] for j in range(self.m)])

    def scores(self, query: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Asymmetric distance computation: the query stays exact, the base is quantised. One small table of inner products
        per sub-space, then each vector's score is a sum of m lookups."""
        d = self.d
        table = np.stack([self.codebooks[j] @ query[j * d:(j + 1) * d] for j in range(self.m)])      # m x ks
        return table[np.arange(self.m)[None, :], codes].sum(1)

    def bytes_per_vector(self) -> int:
        return self.m * (1 if self.ks <= 256 else 2)

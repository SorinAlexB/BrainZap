"""Search autocomplete with a trie: plain traversal versus a top-k cache per node."""
from __future__ import annotations


def _key(item: tuple[str, int]) -> tuple[int, str]:
    word, count = item
    return (-count, word)                 # most frequent first, ties alphabetical


class TrieNode:
    __slots__ = ("children", "count", "top")

    def __init__(self):
        self.children: dict[str, TrieNode] = {}
        self.count = 0                    # how often the query ending here was typed
        self.top: list[tuple[str, int]] = []   # cached top-k (word, count) in this subtree


class Trie:
    """Prefix tree of queries with counts.

    `top_k` by traversal visits the whole subtree under the prefix. With
    `cache_k` set, every node also keeps its subtree's top `cache_k` queries,
    so a lookup only walks the prefix. The cache stays exact because counts
    only ever increase (see the README for why).
    """

    def __init__(self, cache_k: int = 0):
        self.root = TrieNode()
        self.cache_k = cache_k
        self.nodes_visited = 0

    def add(self, word: str, count: int = 1) -> None:
        if count <= 0:
            raise ValueError("counts only increase")
        path = [self.root]
        node = self.root
        for ch in word:
            node = node.children.setdefault(ch, TrieNode())
            path.append(node)
        node.count += count
        if self.cache_k:
            item = (word, node.count)
            for n in path:
                merged = [x for x in n.top if x[0] != word] + [item]
                merged.sort(key=_key)
                n.top = merged[: self.cache_k]

    def _find(self, prefix: str) -> TrieNode | None:
        node = self.root
        for ch in prefix:
            self.nodes_visited += 1
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def top_k(self, prefix: str, k: int) -> list[tuple[str, int]]:
        """The k most frequent queries that start with `prefix`."""
        node = self._find(prefix)
        if node is None:
            return []
        if self.cache_k:
            if k > self.cache_k:
                raise ValueError("k larger than the cache")
            return node.top[:k]
        found: list[tuple[str, int]] = []
        stack = [(node, prefix)]
        while stack:
            n, s = stack.pop()
            self.nodes_visited += 1
            if n.count:
                found.append((s, n.count))
            for ch, child in n.children.items():
                stack.append((child, s + ch))
        found.sort(key=_key)
        return found[:k]


SAMPLE_QUERIES = [
    "machine learning", "machine learning course", "machine translation", "make a website",
    "map reduce", "matrix multiplication", "matrix factorization", "mean squared error",
    "mean absolute error", "median of array", "max pooling", "markov chain",
    "mathematics for machine learning", "model serving", "model monitoring", "monte carlo",
    "mlops", "mnist", "data science", "data engineering", "database index",
    "decision tree", "deep learning", "deep learning book", "diffusion model",
    "dropout", "docker compose", "gradient descent", "gradient boosting", "graph neural network",
    "rate limiter", "random forest", "raft consensus", "redis cache", "recurrent neural network",
    "regression", "reinforcement learning", "relu", "retrieval augmented generation", "rnn",
]


def sample_query_log(n: int, seed: int = 0) -> list[str]:
    """n queries drawn from SAMPLE_QUERIES with Zipf-like popularity (rank r has weight 1/r)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(SAMPLE_QUERIES))            # which query gets which rank
    w = 1.0 / np.arange(1, len(SAMPLE_QUERIES) + 1)
    picks = rng.choice(len(SAMPLE_QUERIES), size=n, p=w / w.sum())
    return [SAMPLE_QUERIES[order[i]] for i in picks]

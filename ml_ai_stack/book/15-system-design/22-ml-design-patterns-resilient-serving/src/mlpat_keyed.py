"""Keyed predictions, sharded batch scoring and top-k merging (chapter 15.22)."""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


def shard_indices(n: int, n_shards: int) -> list[np.ndarray]:
    """Split row numbers 0..n-1 into contiguous shards."""
    return np.array_split(np.arange(n), n_shards)


def score_shards_out_of_order(score_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, keys: Sequence[str],
                              n_shards: int, seed: int = 0, pass_keys: bool = True):
    """Simulate workers that each score one shard and report in a random (seeded) finishing order.

    Returns the list of results in the order they were *finished*; each result is (keys, scores) when
    `pass_keys` is true, else only the scores (what a positional design would collect).
    """
    shards = shard_indices(len(x), n_shards)
    order = np.random.default_rng(seed).permutation(n_shards)
    out = []
    for s in order:
        idx = shards[s]
        scores = score_fn(x[idx])
        out.append(([keys[i] for i in idx], scores) if pass_keys else scores)
    return out


def join_positionally(results: list[np.ndarray]) -> np.ndarray:
    """Concatenate scores in the order the results arrived and treat position i as row i. Wrong if the order differs."""
    return np.concatenate(results)


def join_by_key(results: list[tuple[list[str], np.ndarray]], keys: Sequence[str]) -> np.ndarray:
    """Place every score at the row whose key it carries."""
    lookup = {}
    for ks, sc in results:
        lookup.update(zip(ks, sc))
    return np.array([lookup[k] for k in keys])


def shard_top_k(keys: Sequence[str], scores: np.ndarray, k: int) -> list[tuple[float, str]]:
    """The k best (score, key) pairs of one shard, best first."""
    return heapq.nlargest(k, zip(scores.tolist(), keys))


def merge_top_k(shard_lists: list[list[tuple[float, str]]], k: int) -> list[tuple[float, str]]:
    """Merge per-shard top-k lists into the global top-k. Each shard needs to send only k items."""
    return heapq.nlargest(k, (item for lst in shard_lists for item in lst))


class KeyedModel:
    """Adds pass-through keys to an existing model without changing its old call.

    `predict(x)` is exactly the old behaviour. `predict_keyed(keys, x)` returns {key: prediction}.
    """

    def __init__(self, model):
        self.model = model

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def predict_keyed(self, keys: Sequence, x: np.ndarray) -> dict:
        if len(keys) != len(x):
            raise ValueError("one key per row")
        return dict(zip(keys, self.model.predict(x).tolist()))


@dataclass(frozen=True)
class RequestKey:
    """Key of one row in a batch that merges requests from several clients."""
    client: str
    request: int
    row: int
    segment: str = ""


def run_merged_batch(model_fn: Callable[[np.ndarray], np.ndarray], requests: list[tuple[str, int, str, np.ndarray]]):
    """Concatenate (client, request id, segment, X) requests into one model call (as a dynamic batcher does),
    keep a RequestKey per row, and return {RequestKey: prediction}."""
    keys, rows = [], []
    for client, rid, segment, x in requests:
        for r in range(len(x)):
            keys.append(RequestKey(client, rid, r, segment))
            rows.append(x[r])
    preds = model_fn(np.array(rows))
    return dict(zip(keys, np.asarray(preds).tolist()))


def results_for_client(results: dict, client: str) -> dict:
    return {k: v for k, v in results.items() if k.client == client}


def accuracy_by_segment(results: dict, truth: dict) -> dict[str, float]:
    """Slice evaluation by the segment carried in the key."""
    by_seg: dict[str, list[bool]] = {}
    for k, v in results.items():
        by_seg.setdefault(k.segment, []).append(bool(v == truth[k]))
    return {s: float(np.mean(v)) for s, v in sorted(by_seg.items())}

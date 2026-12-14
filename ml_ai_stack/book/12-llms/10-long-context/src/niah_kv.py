"""Needle-in-a-haystack harness and KV-saving attention layouts (chapter 12.10, Steps 9 and 10)."""
from __future__ import annotations

import math

import torch


def needle_trial(length: int, depth: float, beta: float, dim: int = 16, n_values: int = 50,
                 edge_bonus: float = 0.0, seed: int = 0) -> bool:
    """One retrieval: does a single-head attention reader pull out the needle's value?

    The context has `length` (key, value) pairs; keys are random unit vectors and values are random
    ids. One pair, at fractional position `depth` (0 = first, 1 = last), is the needle. The query is
    the needle's key. Scores are beta * cosine plus a U-shaped position bonus `edge_bonus` that is
    largest at the two ends (a stand-in for a model that favours the start and the end).
    The reader answers with the value that has the largest attention mass.
    """
    g = torch.Generator().manual_seed(seed)
    keys = torch.nn.functional.normalize(torch.randn(length, dim, generator=g), dim=-1)
    values = torch.randint(0, n_values, (length,), generator=g)
    pos = min(length - 1, int(round(depth * (length - 1))))
    q = keys[pos]
    values[pos] = n_values  # an id no distractor can have, so a coincidence cannot count
    x = torch.linspace(-1, 1, length)
    scores = beta * (keys @ q) + edge_bonus * x ** 2
    w = torch.softmax(scores, dim=0)
    mass = torch.zeros(n_values + 1).index_add_(0, values, w)
    return int(mass.argmax()) == n_values


def niah_grid(lengths: list[int], depths: list[float], beta: float, edge_bonus: float = 0.0,
              trials: int = 30, seed: int = 0) -> list[list[float]]:
    """Success rate for every (depth, length) cell: rows are depths, columns are lengths."""
    return [[sum(needle_trial(L, d, beta, edge_bonus=edge_bonus, seed=seed + t) for t in range(trials)) / trials
             for L in lengths] for d in depths]


def kv_cache_shared(n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int, share_every: int = 1,
                    batch: int = 1, bytes_per_value: int = 2) -> int:
    """KV bytes when groups of `share_every` consecutive layers reuse one layer's keys and values."""
    stored_layers = math.ceil(n_layers / share_every)
    return 2 * stored_layers * n_kv_heads * head_dim * seq_len * batch * bytes_per_value


def kv_cache_interleaved(n_layers: int, n_kv_heads: int, head_dim: int, seq_len: int, window: int,
                         global_every: int, batch: int = 1, bytes_per_value: int = 2) -> int:
    """KV bytes when every `global_every`-th layer attends to all tokens and the others to `window`."""
    n_global = n_layers // global_every
    n_local = n_layers - n_global
    tokens = n_global * seq_len + n_local * min(window, seq_len)
    return 2 * tokens * n_kv_heads * head_dim * batch * bytes_per_value

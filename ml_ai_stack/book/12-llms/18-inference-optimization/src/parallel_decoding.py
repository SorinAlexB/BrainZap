"""Drafting from the prompt, Jacobi decoding and a Medusa-style tree mask (chapter 12.18, Step 10).

All three keep greedy output exactly: they only change how many target-model calls it takes.
`argmax_fn(seq, m)` is the target model: it returns the greedy next token after each of the last m
prefixes of `seq`, i.e. the arg-max predictions at the last m positions, from ONE forward pass.
"""
from __future__ import annotations

from typing import Callable, Sequence

import torch

ArgmaxFn = Callable[[list[int], int], list[int]]


def gpt_argmax_fn(model) -> ArgmaxFn:
    @torch.no_grad()
    def fn(seq: list[int], m: int) -> list[int]:
        logits, _ = model(torch.tensor([seq[-model.cfg.context_length:]]))
        return logits[0, -m:].argmax(-1).tolist()
    return fn


def plain_greedy(argmax_fn: ArgmaxFn, prompt: Sequence[int], n_new: int) -> tuple[list[int], int]:
    """One target call per new token."""
    seq = list(prompt)
    for _ in range(n_new):
        seq.append(argmax_fn(seq, 1)[0])
    return seq, n_new


def scripted_target(prompt_len: int, output: Sequence[int], pad: int = 0) -> ArgmaxFn:
    """A fake target model whose greedy output is `output`, whatever it is shown (for copy-and-edit tasks)."""
    def fn(seq: list[int], m: int) -> list[int]:
        first = len(seq) - m + 1 - prompt_len           # index in `output` of the token after the first of the m prefixes
        return [output[first + i] if 0 <= first + i < len(output) else pad for i in range(m)]
    return fn


# ---------------- prompt lookup ("inference with reference") ----------------

def lookup_draft(seq: Sequence[int], k: int, max_ngram: int = 4, min_ngram: int = 1) -> list[int]:
    """Propose the k tokens that followed the most recent earlier occurrence of the longest matching suffix.

    Tries suffix lengths max_ngram, max_ngram - 1, ..., min_ngram and returns [] when nothing matches.
    """
    seq = list(seq)
    for n in range(min(max_ngram, len(seq) - 1), min_ngram - 1, -1):
        suffix = seq[-n:]
        for i in range(len(seq) - n - 1, -1, -1):          # most recent earlier match first
            if seq[i:i + n] == suffix:
                follow = seq[i + n:i + n + k]
                if follow:
                    return follow
    return []


def prompt_lookup_generate(argmax_fn: ArgmaxFn, prompt: Sequence[int], n_new: int, k: int = 5,
                           max_ngram: int = 4) -> tuple[list[int], int, int]:
    """Greedy decoding with drafts copied from the context. Returns (sequence, target calls, drafted tokens accepted)."""
    seq, calls, accepted_total = list(prompt), 0, 0
    goal = len(prompt) + n_new
    while len(seq) < goal:
        draft = lookup_draft(seq, min(k, goal - len(seq) - 1) if goal - len(seq) > 1 else 0, max_ngram)
        preds = argmax_fn(seq + draft, len(draft) + 1)      # preds[j]: greedy token after seq + draft[:j]
        calls += 1
        j = 0
        while j < len(draft) and preds[j] == draft[j]:
            j += 1
        seq += draft[:j] + [preds[j]]                       # accepted drafts, then the target's own token
        accepted_total += j
    return seq[:goal], calls, accepted_total


# ---------------- Jacobi decoding ----------------

def jacobi_decode(argmax_fn: ArgmaxFn, prefix: Sequence[int], k: int, init: int = 0) -> tuple[list[int], int]:
    """Greedy k-token continuation by fixed-point iteration.

    Start from a window of k guesses. In each iteration one parallel pass recomputes every window entry
    from the prefix plus the current guesses before it. When a pass leaves the window unchanged it is
    the greedy continuation. Entry i is correct after at most i + 1 passes, so at most k + 1 passes
    (the last one only confirms). Returns (window, passes).
    """
    window = [init] * k
    passes = 0
    while True:
        preds = argmax_fn(list(prefix) + window, k + 1)      # preds[i]: greedy token after prefix + window[:i]
        passes += 1
        new = preds[:k]
        if new == window:
            return window, passes
        window = new


# ---------------- Medusa-style tree mask ----------------

def tree_mask(parents: Sequence[int]) -> torch.Tensor:
    """Attention mask for a candidate tree. parents[i] is the parent of node i (-1 for the root, which must be
    node 0); parents must come before their children. mask[i, j] is True when node j is node i or one of its
    ancestors: a token in a branch sees its own branch only."""
    n = len(parents)
    mask = torch.zeros(n, n, dtype=torch.bool)
    for i in range(n):
        j = i
        while j != -1:
            mask[i, j] = True
            j = parents[j]
    return mask


def tree_depths(parents: Sequence[int]) -> list[int]:
    """Position offset of each node: its depth below the root (used as the position id)."""
    depth = []
    for i, p in enumerate(parents):
        depth.append(0 if p == -1 else depth[p] + 1)
    return depth


def candidate_tree(width_per_head: Sequence[int]) -> list[int]:
    """Parents of a tree where head h proposes width_per_head[h] candidates under every node of the level above."""
    parents, level = [-1], [0]
    for w in width_per_head:
        nxt = []
        for node in level:
            for _ in range(w):
                parents.append(node)
                nxt.append(len(parents) - 1)
        level = nxt
    return parents


def branch_paths(parents: Sequence[int]) -> list[list[int]]:
    """Every root-to-leaf path as a list of node ids."""
    children = {i: [] for i in range(len(parents))}
    for i, p in enumerate(parents):
        if p != -1:
            children[p].append(i)
    paths = []

    def walk(node, path):
        path = path + [node]
        if not children[node]:
            paths.append(path)
        for c in children[node]:
            walk(c, path)
    walk(0, [])
    return paths

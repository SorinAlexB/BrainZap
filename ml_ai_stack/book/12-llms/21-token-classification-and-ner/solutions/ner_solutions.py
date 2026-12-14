"""Solutions for chapter 12.21 exercises."""
from __future__ import annotations

import torch

from ner_toolkit import IGNORE, TAG_ID, TAGS, Span, bio_to_spans, count_invalid_transitions


def lenient_vs_strict_spans(tags: list[str]) -> tuple[list[Span], list[Span]]:
    """Exercise 1. Spans from `bio_to_spans` (lenient: an I-X after O starts a span) and a strict reading that drops
    every span whose first tag is not B-."""
    lenient = bio_to_spans(tags)
    strict = [(s, e, t) for s, e, t in lenient if tags[s].startswith("B-")]
    return lenient, strict


def per_type_f1(gold: list[list[Span]], pred: list[list[Span]], types: list[str]) -> dict[str, float]:
    """Exercise 2. Entity F1 computed separately for every type."""
    out = {}
    for t in types:
        g = [[s for s in sent if s[2] == t] for sent in gold]
        p = [[s for s in sent if s[2] == t] for sent in pred]
        tp = sum(len(set(a) & set(b)) for a, b in zip(g, p))
        n_p, n_g = sum(len(x) for x in p), sum(len(x) for x in g)
        prec, rec = (tp / n_p if n_p else 0.0), (tp / n_g if n_g else 0.0)
        out[t] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return out


def tokens_ignored(labels: torch.Tensor) -> float:
    """Exercise 3. Fraction of positions the loss skips (label -100)."""
    return float((labels == IGNORE).float().mean())


def greedy_repair(tags: list[str]) -> list[str]:
    """Exercise 4. Repair an invalid sequence without a model: an I-X that does not follow B-X or I-X becomes B-X."""
    out, prev = [], "O"
    for t in tags:
        if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
            t = "B-" + t[2:]
        out.append(t)
        prev = t
    return out


def n_valid_sequences(length: int) -> int:
    """Exercise 5. The number of tag sequences of the given length that obey the IOB2 grammar (brute force over 9^length
    is feasible for length up to 5)."""
    import itertools
    return sum(1 for seq in itertools.product(TAGS, repeat=length) if count_invalid_transitions(list(seq)) == 0)

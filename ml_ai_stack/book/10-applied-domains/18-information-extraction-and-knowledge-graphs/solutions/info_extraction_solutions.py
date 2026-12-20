"""Reference solutions for the chapter 10.18 exercises."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import torch

from info_extraction import PATTERNS, TransE, TripleStore, link_prediction, pattern_extract


def bootstrap_patterns(sentences, seed_pairs: dict, rounds: int = 2, min_count: int = 3) -> dict:
    """DIPRE/Snowball-style bootstrapping: from known (head, tail) pairs per relation, harvest the words
    between the mentions in sentences that mention a known pair, keep phrases seen at least min_count times,
    and use them to find new pairs. Returns {relation: set of phrases}."""
    pairs = {r: set(p) for r, p in seed_pairs.items()}
    phrases = {r: set() for r in seed_pairs}
    for _ in range(rounds):
        for r in pairs:
            c = Counter()
            for s in sentences:
                if (s["head"], s["tail"]) in pairs[r]:
                    i, j = s["text"].find(s["head_text"]), s["text"].find(s["tail_text"])
                    if 0 <= i < j:
                        mid = s["text"][i + len(s["head_text"]):j].strip()
                        if mid and "(" not in mid:
                            c[mid] += 1
            phrases[r] |= {m for m, n in c.items() if n >= min_count}
            for s in sentences:
                i, j = s["text"].find(s["head_text"]), s["text"].find(s["tail_text"])
                if 0 <= i < j and s["text"][i + len(s["head_text"]):j].strip() in phrases[r]:
                    pairs[r].add((s["head"], s["tail"]))
    return phrases


def per_relation_f1(pred, gold) -> dict:
    """F1 for each relation separately, which shows where an extractor is weak."""
    out = {}
    for r in sorted({g for g in gold if g} | {p for p in pred if p}):
        tp = sum(p == g == r for p, g in zip(pred, gold))
        npred, ngold = sum(p == r for p in pred), sum(g == r for g in gold)
        prec, rec = tp / max(npred, 1), tp / max(ngold, 1)
        out[r] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return out


def at_least_one(world, sentences, scores_fn) -> dict:
    """Multi-instance aggregation (Riedel et al. 2010): predict a relation for an entity pair if at least one
    of its sentences is classified with it. scores_fn maps a list of sentences to relation predictions.
    Returns {(head, tail): set of relations}."""
    by_pair = defaultdict(list)
    for s in sentences:
        by_pair[(s["head"], s["tail"])].append(s)
    out = {}
    for pair, ss in by_pair.items():
        out[pair] = {p for p in scores_fn(ss) if p}
    return out


def rule_link_predictor(store: TripleStore, person: str) -> list:
    """Predict a person's employer by rule: companies headquartered in the city where they were born."""
    return sorted(b["?o"] for b in store.query([(person, "born_in", "?c"), ("?o", "headquartered_in", "?c")]))


def distmult_score(model: TransE, h, r, t):
    """DistMult (Yang et al. 2015) scores a triple by the trilinear product sum(h * r * t), reusing TransE's
    embedding tables. It is symmetric in h and t, so it cannot tell (a, r, b) from (b, r, a)."""
    return (model.E(h) * model.R(r) * model.E(t)).sum(-1)

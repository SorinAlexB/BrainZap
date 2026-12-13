"""Core LLM evaluation metrics from scratch (chapter 12.19).

Perplexity, normalised exact match and token F1 (the SQuAD-style definitions),
the unbiased pass@k estimator of Chen et al. (2021), and a Wilson confidence
interval for an accuracy measured on a finite benchmark.
"""
from __future__ import annotations

import math
import re
import string
from collections import Counter
from itertools import combinations
from typing import Sequence


# ---------------------------------------------------------------- perplexity
def perplexity(token_nlls: Sequence[float]) -> float:
    """exp of the mean negative log-likelihood (in nats) per token."""
    if len(token_nlls) == 0:
        raise ValueError("need at least one token")
    return math.exp(sum(token_nlls) / len(token_nlls))


def bits_per_unit(total_nll_nats: float, n_units: int) -> float:
    """Total NLL in nats converted to bits, per unit (character, byte or word).

    Unlike per-token perplexity this does not depend on how the text was split into
    tokens, only on what unit you divide by, so models with different tokenizers are
    comparable if you divide by the same unit (usually characters or bytes).
    """
    return total_nll_nats / math.log(2) / n_units


# --------------------------------------------------- exact match and token F1
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(s: str) -> str:
    """Lowercase, strip punctuation and the articles a/an/the, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(prediction: str, golds: Sequence[str]) -> float:
    """1.0 if the normalised prediction equals any normalised gold answer, else 0.0."""
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(g) for g in golds))


def token_f1(prediction: str, gold: str) -> float:
    """F1 between the bags of tokens of prediction and gold (after normalisation).

    precision = overlap / len(prediction tokens), recall = overlap / len(gold tokens),
    where overlap counts each token at most as often as it appears in both.
    """
    p, g = normalize_answer(prediction).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)                       # both empty counts as a match
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def best_f1(prediction: str, golds: Sequence[str]) -> float:
    """Highest token F1 over the acceptable gold answers."""
    return max(token_f1(prediction, g) for g in golds)


# ------------------------------------------------------------------- pass@k
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of pass@k from n samples of which c are correct (Chen et al. 2021).

    pass@k = 1 - C(n - c, k) / C(n, k): one minus the chance that k samples drawn
    without replacement from the n are all wrong. Computed as the product form
    1 - prod_{i = n-c+1}^{n} (1 - k / i), which avoids huge binomials.
    """
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("need 0 <= c <= n and 1 <= k <= n")
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def pass_at_k_brute_force(correct: Sequence[bool], k: int) -> float:
    """Average over every size-k subset of the samples of 'at least one is correct'."""
    subsets = list(combinations(range(len(correct)), k))
    return sum(any(correct[i] for i in s) for s in subsets) / len(subsets)


def plug_in_pass_at_k(n: int, c: int, k: int) -> float:
    """The tempting biased estimator: 1 - (1 - c/n)^k."""
    return 1.0 - (1.0 - c / n) ** k


def expected_estimates(p: float, n: int, k: int) -> tuple[float, float]:
    """Exact expectations over c ~ Binomial(n, p) of the unbiased and the plug-in estimators."""
    unbiased = plug = 0.0
    for c in range(n + 1):
        w = math.comb(n, c) * p ** c * (1 - p) ** (n - c)
        unbiased += w * pass_at_k(n, c, k)
        plug += w * plug_in_pass_at_k(n, c, k)
    return unbiased, plug


# ------------------------------------------------------ uncertainty of a score
def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (95% by default)."""
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("need n > 0 and 0 <= successes <= n")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half

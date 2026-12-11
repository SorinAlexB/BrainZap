"""A character n-gram language model with add-k smoothing, for perplexity demos (chapter 12.19)."""
from __future__ import annotations

import math
from collections import Counter


class CharNgram:
    """P(next char | previous order-1 chars) with add-k smoothing over a fixed alphabet."""

    def __init__(self, order: int, alphabet: str, k: float = 0.1):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order, self.alphabet, self.k = order, alphabet, k
        self.context_counts: Counter[str] = Counter()
        self.pair_counts: Counter[tuple[str, str]] = Counter()

    def fit(self, text: str) -> "CharNgram":
        n = self.order - 1
        for i in range(n, len(text)):
            ctx = text[i - n:i]
            self.context_counts[ctx] += 1
            self.pair_counts[(ctx, text[i])] += 1
        return self

    def prob(self, ctx: str, ch: str) -> float:
        V = len(self.alphabet)
        return (self.pair_counts[(ctx, ch)] + self.k) / (self.context_counts[ctx] + self.k * V)

    def nlls(self, text: str) -> list[float]:
        """Negative log-likelihood (nats) of every character that has a full context."""
        n = self.order - 1
        return [-math.log(self.prob(text[i - n:i], text[i])) for i in range(n, len(text))]

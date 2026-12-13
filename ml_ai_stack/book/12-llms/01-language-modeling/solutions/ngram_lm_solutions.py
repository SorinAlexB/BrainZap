"""Reference solutions for the chapter 12.1 exercises.

Exercise 1 (by hand). Bigram counts after "a": b:3, c:1, a:0, with V = 3.
Add-1: P(b|a) = (3+1)/(4+3) = 4/7, P(c|a) = 2/7, P(a|a) = 1/7. They sum to 1.
The text "ab" scored as P(b|a) alone has NLL -ln(4/7) = 0.560 nats and
perplexity 7/4 = 1.75.

Exercise 2 (units). 1.5 nats per character is 1.5 / ln 2 = 2.164 bits per
character. Perplexity is e^1.5 = 4.48 either way (2^2.164 = 4.48). A model that
predicts uniformly over V symbols has H = ln V, so PPL = V.

Exercise 3 (why not the test text). If k is chosen to minimise the score on
the test text, the test score is no longer an honest estimate of performance on
unseen text: k has been fitted to it. Tune on validation, report on test once.

Exercise 4 (interpolation). Each P_j is a distribution and the lambdas are
non-negative and sum to 1, so the mixture is non-negative and sums to
sum_j lambda_j * 1 = 1. Weights [0.01, 0.04, 0.15, 0.4, 0.4] for orders 1 to 5
give a validation perplexity of 4.69, below the best single 4-gram's 5.22. Short
contexts supply a sensible estimate when the long context is rare or unseen,
instead of add-k's uniform guess, and the long contexts supply sharpness when
they have evidence.

Exercise 5 (tokenizers). Model A: 1.60 / ln 2 = 2.31 bits per character.
Model B: 4.9 * 9000 / 30000 / ln 2 = 2.12 bits per character. B is better.
Comparing 1.60 with 4.9 directly is meaningless because a token covers more
than one character (here 30000 / 9000 = 3.3 on average), so a per-token loss is
paid over more text; only a per-character (or per-byte) total is comparable.
"""
from __future__ import annotations

import math

from ngram_lm import CharNGram, PAD


def perplexity_from_probs(probs: list[float]) -> float:
    """Perplexity of a text given the model's probability for each of its symbols."""
    if not probs:
        raise ValueError("need at least one probability")
    if any(p <= 0 for p in probs):
        return math.inf
    return math.exp(-sum(math.log(p) for p in probs) / len(probs))


def best_k(train: str, val: str, n: int, ks: list[float], vocab: list[str] | None = None) -> tuple[float, float]:
    """Exercise 3: the add-k value with the lowest validation perplexity, and that perplexity."""
    vocab = sorted(set(train) | set(val)) if vocab is None else vocab
    scores = [(CharNGram(n, k).fit(train, vocab).perplexity(val), k) for k in ks]
    ppl, k = min(scores)
    return k, ppl


class InterpolatedNGram:
    """Exercise 4: P(c|h) = sum_j lambdas[j] * P_j(c | last j characters), orders 1..n."""

    def __init__(self, lambdas: list[float], k: float = 0.01):
        if abs(sum(lambdas) - 1) > 1e-9 or any(l < 0 for l in lambdas):
            raise ValueError("lambdas must be non-negative and sum to 1")
        self.lambdas = lambdas
        self.models = [CharNGram(j + 1, k) for j in range(len(lambdas))]

    def fit(self, text: str, vocab: list[str]) -> "InterpolatedNGram":
        for m in self.models:
            m.fit(text, vocab)
        self.vocab = sorted(vocab)
        return self

    def prob(self, history: str, char: str) -> float:
        return sum(l * m.prob(history, char) for l, m in zip(self.lambdas, self.models))

    def perplexity(self, text: str) -> float:
        n = len(self.models)
        padded = PAD * (n - 1) + text
        total = sum(-math.log(self.prob(padded[i - n + 1:i], padded[i])) for i in range(n - 1, len(padded)))
        return math.exp(total / len(text))


def bits_per_char(nll_nats_per_token: float, n_tokens: int, n_chars: int) -> float:
    """Exercise 5: convert a per-token cross-entropy into bits per character.

    Total information is nll * n_tokens nats; divide by ln 2 for bits and by the
    number of characters to normalise. This makes models with different
    tokenizers comparable on the same text.
    """
    if n_chars <= 0:
        raise ValueError("n_chars must be positive")
    return nll_nats_per_token * n_tokens / math.log(2) / n_chars

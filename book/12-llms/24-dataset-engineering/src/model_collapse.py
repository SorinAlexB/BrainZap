"""Model collapse: refitting a model on its own samples, generation after generation (chapter 12.24, Step 7)."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

import numpy as np


# ------------------------------------------------------------------ a Gaussian

def gaussian_generations(n: int = 10, gens: int = 10, real_fraction: float = 0.0, runs: int = 400, seed: int = 0
                         ) -> dict[str, np.ndarray]:
    """Fit a Gaussian by maximum likelihood to n samples, draw n new samples from the fit, refit, and repeat.
    With real_fraction f, every generation's training set is a share f of fresh draws from the original N(0, 1) plus
    a share 1 - f of the previous model's samples. Returns, per generation 0..gens and over `runs` independent
    chains: the mean fitted std, and the share of chains whose fitted std has fallen below half the true value."""
    rng = np.random.default_rng(seed)
    n_real = int(round(real_fraction * n))
    std = np.zeros((runs, gens + 1))
    for r in range(runs):
        data = rng.standard_normal(n)
        for g in range(gens + 1):
            mu, sd = data.mean(), data.std()
            std[r, g] = sd
            data = np.concatenate([rng.standard_normal(n_real), rng.normal(mu, sd, n - n_real)])
    return {"std": std.mean(0), "collapsed": (std < 0.5).mean(0)}


# ------------------------------------------------------------------ a character n-gram model

class CharNgram:
    """A character-level model of order `order` (it conditions on order - 1 characters) with maximum-likelihood
    counts and no smoothing, so any context it has never seen continues with a random known character."""

    def __init__(self, order: int = 3) -> None:
        self.order = order
        self.counts: dict[str, Counter] = defaultdict(Counter)
        self.alphabet: list[str] = []

    def fit(self, text: str) -> "CharNgram":
        self.counts = defaultdict(Counter)
        k = self.order - 1
        for i in range(k, len(text)):
            self.counts[text[i - k:i]][text[i]] += 1
        self.alphabet = sorted(set(text))
        return self

    def sample(self, n: int, rng: random.Random, start: str | None = None) -> str:
        k = self.order - 1
        out = start or rng.choice(sorted(self.counts))
        while len(out) < n:
            ctx = out[-k:] if k else ""
            c = self.counts.get(ctx)
            if not c:
                out += rng.choice(self.alphabet)
                continue
            chars, weights = zip(*c.items())
            out += rng.choices(chars, weights)[0]
        return out


def distinct_ngrams(text: str, n: int = 3) -> int:
    return len({text[i:i + n] for i in range(len(text) - n + 1)})


def ngram_entropy(text: str, n: int = 3) -> float:
    """Shannon entropy in bits of the character n-gram distribution of a text."""
    c = Counter(text[i:i + n] for i in range(len(text) - n + 1))
    tot = sum(c.values())
    return -sum(v / tot * math.log2(v / tot) for v in c.values())


def ngram_generations(real: str, gens: int = 8, real_fraction: float = 0.0, order: int = 3, seed: int = 0) -> list[dict[str, float]]:
    """Fit on `real`, sample a text of the same length, refit on it (mixed with a share real_fraction of the real
    text if requested), and repeat. Records for each generation the number of distinct trigrams and their entropy."""
    rng = random.Random(seed)
    n = len(real)
    data = real
    history = []
    for g in range(gens + 1):
        history.append({"gen": g, "distinct": distinct_ngrams(data), "entropy": ngram_entropy(data)})
        model = CharNgram(order).fit(data)
        synth = model.sample(n, rng)
        n_real = int(round(real_fraction * n))
        start = rng.randrange(0, max(1, n - n_real))
        data = real[start:start + n_real] + synth[:n - n_real] if n_real else synth
    return history

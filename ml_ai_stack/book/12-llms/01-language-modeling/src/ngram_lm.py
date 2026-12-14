"""Character-level n-gram and neural language models from chapter 12.1."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import torch
from torch import nn

PAD = "\x02"  # start-of-text padding symbol; never part of the vocabulary


class CharNGram:
    """An n-gram model over characters with add-k smoothing.

    P(c | h) = (count(h, c) + k) / (count(h) + k * V), where h is the previous
    n - 1 characters and V is the vocabulary size.
    """

    def __init__(self, n: int, k: float = 1.0):
        if n < 1:
            raise ValueError("n must be >= 1")
        if k < 0:
            raise ValueError("k must be >= 0")
        self.n, self.k = n, k
        self.counts: dict[str, Counter] = defaultdict(Counter)
        self.totals: Counter = Counter()
        self.vocab: list[str] = []
        self.index: dict[str, int] = {}

    def fit(self, text: str, vocab: list[str] | None = None) -> "CharNGram":
        self.vocab = sorted(set(text)) if vocab is None else sorted(vocab)
        self.index = {c: i for i, c in enumerate(self.vocab)}
        padded = PAD * (self.n - 1) + text
        for i in range(self.n - 1, len(padded)):
            h, c = padded[i - self.n + 1:i], padded[i]
            self.counts[h][c] += 1
            self.totals[h] += 1
        return self

    def prob(self, history: str, char: str) -> float:
        """P(char | last n-1 characters of history)."""
        h = self._context(history)
        V = len(self.vocab)
        num = self.counts[h][char] + self.k if h in self.counts else self.k
        den = self.totals[h] + self.k * V
        if den == 0:  # k = 0 and unseen history: fall back to uniform
            return 1.0 / V
        return num / den

    def distribution(self, history: str) -> np.ndarray:
        """The full next-character distribution, ordered like self.vocab."""
        h = self._context(history)
        V = len(self.vocab)
        cnt = self.counts.get(h, {})
        den = self.totals[h] + self.k * V
        if den == 0:
            return np.full(V, 1.0 / V)
        return np.array([(cnt.get(c, 0) + self.k) / den for c in self.vocab])

    def nll(self, text: str) -> float:
        """Average negative log-likelihood in nats per character."""
        padded = PAD * (self.n - 1) + text
        total = 0.0
        for i in range(self.n - 1, len(padded)):
            p = self.prob(padded[i - self.n + 1:i], padded[i])
            total += -math.log(p) if p > 0 else math.inf
        return total / len(text)

    def perplexity(self, text: str) -> float:
        return math.exp(self.nll(text))

    def sample(self, length: int, seed: int = 0, prompt: str = "") -> str:
        rng = np.random.default_rng(seed)
        out = prompt
        for _ in range(length):
            p = self.distribution(PAD * (self.n - 1) + out)
            out += self.vocab[rng.choice(len(self.vocab), p=p / p.sum())]
        return out

    def _context(self, history: str) -> str:
        if self.n == 1:
            return ""
        return (PAD * (self.n - 1) + history)[-(self.n - 1):]


def make_windows(ids: torch.Tensor, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    """All (previous `context` ids, next id) pairs from a 1-D id tensor."""
    X = ids.unfold(0, context, 1)[:-1]  # (N - context, context)
    y = ids[context:]
    return X, y


class MLPLanguageModel(nn.Module):
    """Bengio-style neural LM: embed the last `context` tokens, concatenate, MLP, logits."""

    def __init__(self, vocab_size: int, context: int, d_embed: int = 16, d_hidden: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_embed)
        self.net = nn.Sequential(
            nn.Linear(context * d_embed, d_hidden), nn.Tanh(), nn.Linear(d_hidden, vocab_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, context) -> (B, V)
        return self.net(self.embed(x).flatten(1))


def train_lm(model: nn.Module, X: torch.Tensor, y: torch.Tensor, steps: int = 1000,
             batch: int = 256, lr: float = 3e-3, seed: int = 0) -> list[float]:
    """Minibatch Adam on cross-entropy. Returns the loss at every step."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(X), (batch,), generator=g)
        loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def eval_nll(model: nn.Module, X: torch.Tensor, y: torch.Tensor, batch: int = 4096) -> float:
    """Average cross-entropy in nats over the whole set."""
    model.eval()
    total = 0.0
    for i in range(0, len(X), batch):
        total += nn.functional.cross_entropy(model(X[i:i + batch]), y[i:i + batch], reduction="sum").item()
    model.train()
    return total / len(X)

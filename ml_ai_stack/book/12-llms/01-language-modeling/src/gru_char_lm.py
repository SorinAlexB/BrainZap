"""A character-level GRU language model, stateless vs stateful training, and temperature sampling (chapter 12.1)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class StatefulBatcher:
    """Cut a 1-D id tensor into `batch` parallel streams and yield consecutive chunks of `bptt` steps.

    Row i of batch b+1 starts exactly where row i of batch b ended, so a recurrent state carried from one batch to the
    next continues the same text. Yields (x, y) with y = x shifted by one position; shapes (batch, bptt)."""

    def __init__(self, ids: torch.Tensor, batch: int, bptt: int):
        n = (len(ids) - 1) // batch                       # tokens per stream (one spare id for the last target)
        self.x = ids[:n * batch].view(batch, n)
        self.y = ids[1:n * batch + 1].view(batch, n)
        self.bptt, self.n = bptt, n

    def __len__(self) -> int:
        return self.n // self.bptt

    def __iter__(self):
        for b in range(len(self)):
            s = b * self.bptt
            yield self.x[:, s:s + self.bptt], self.y[:, s:s + self.bptt]


class GRUCharLM(nn.Module):
    def __init__(self, vocab_size: int, d_embed: int = 32, d_hidden: int = 256, n_layers: int = 1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_embed)
        self.gru = nn.GRU(d_embed, d_hidden, n_layers, batch_first=True)
        self.out = nn.Linear(d_hidden, vocab_size)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None):
        """x (B, T) ids -> logits (B, T, V) and the final hidden state (layers, B, H)."""
        o, h = self.gru(self.embed(x), h)
        return self.out(o), h


def train_gru(model: GRUCharLM, ids: torch.Tensor, stateful: bool, steps: int = 600, batch: int = 64, bptt: int = 64,
              lr: float = 3e-3, seed: int = 0) -> list[float]:
    """Train with truncated backpropagation through time.

    Stateless: each step takes `batch` random windows of length bptt and starts from a zero state.
    Stateful: sweep the text in order with a StatefulBatcher and carry the hidden state to the next batch, detached
    so the gradient does not flow back through earlier batches (that would make the graph grow without bound)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    if stateful:
        batcher = StatefulBatcher(ids, batch, bptt)
        h, it = None, iter(batcher)
        for _ in range(steps):
            try:
                x, y = next(it)
            except StopIteration:
                it, h = iter(batcher), None
                x, y = next(it)
            logits, h = model(x, h)
            h = h.detach()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
    else:
        for _ in range(steps):
            starts = torch.randint(0, len(ids) - bptt - 1, (batch,), generator=g)
            x = torch.stack([ids[s:s + bptt] for s in starts])
            y = torch.stack([ids[s + 1:s + bptt + 1] for s in starts])
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
    return losses


@torch.no_grad()
def eval_nll_stream(model: GRUCharLM, ids: torch.Tensor, chunk: int = 256) -> float:
    """Mean cross-entropy (nats per character) over a text read as ONE stream with the state carried along."""
    model.eval()
    h, total, count = None, 0.0, 0
    for s in range(0, len(ids) - 1, chunk):
        x = ids[s:s + chunk][None]
        y = ids[s + 1:s + chunk + 1][None]
        x = x[:, :y.shape[1]]
        logits, h = model(x, h)
        total += F.cross_entropy(logits[0], y[0], reduction="sum").item()
        count += y.shape[1]
    model.train()
    return total / count


@torch.no_grad()
def eval_nll_windows(model: GRUCharLM, ids: torch.Tensor, window: int = 64) -> float:
    """Same text, but cut into independent windows that each start from a zero state (what the model sees if it is
    only ever given `window` characters of context)."""
    model.eval()
    total, count = 0.0, 0
    for s in range(0, len(ids) - window, window):
        x, y = ids[s:s + window][None], ids[s + 1:s + window + 1][None]
        logits, _ = model(x)
        total += F.cross_entropy(logits[0], y[0], reduction="sum").item()
        count += window
    model.train()
    return total / count


def temperature_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """softmax(logits / T); T -> 0 is greedy, T = 1 the model's own distribution, T large flattens it."""
    return torch.softmax(logits / temperature, dim=-1)


@torch.no_grad()
def sample_text(model: GRUCharLM, prompt_ids: list[int], n: int, temperature: float = 1.0, seed: int = 0) -> list[int]:
    """Feed the prompt, then draw n characters one at a time, carrying the hidden state."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    ids = list(prompt_ids)
    logits, h = model(torch.tensor([ids]))
    for _ in range(n):
        p = temperature_probs(logits[0, -1], temperature)
        nxt = int(torch.multinomial(p, 1, generator=g))
        ids.append(nxt)
        logits, h = model(torch.tensor([[nxt]]), h)
    model.train()
    return ids


def perplexity(nll: float) -> float:
    return math.exp(nll)

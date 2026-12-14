"""A memory task for recurrent nets: read a sequence of tokens, then output the first one."""
from __future__ import annotations

import torch
from torch import nn


def first_token_batch(batch: int, length: int, n_tokens: int = 8, generator: torch.Generator | None = None):
    """Random token sequences of shape (batch, length) and the label = the first token."""
    seq = torch.randint(0, n_tokens, (batch, length), generator=generator)
    return seq, seq[:, 0].clone()


class SequenceClassifier(nn.Module):
    """Embed tokens, run an RNN / LSTM / GRU, classify from the last hidden state."""

    def __init__(self, kind: str, n_tokens: int = 8, hidden: int = 32, forget_bias: float | None = None) -> None:
        super().__init__()
        self.embed = nn.Embedding(n_tokens, hidden)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = rnn_cls(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_tokens)
        if kind == "lstm" and forget_bias is not None:
            with torch.no_grad():                # gate order is i, f, g, o: the f slice is [H:2H]
                self.rnn.bias_ih_l0[hidden:2 * hidden].fill_(forget_bias)
                self.rnn.bias_hh_l0[hidden:2 * hidden].zero_()

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(self.embed(seq))       # out: (batch, length, hidden)
        return self.head(out[:, -1])


def train_memory_task(kind: str, length: int, steps: int = 300, batch: int = 64, lr: float = 3e-3,
                      seed: int = 0, forget_bias: float | None = None) -> tuple[nn.Module, float]:
    """Train on fresh random batches; return the model and its accuracy on 1,000 new sequences."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = SequenceClassifier(kind, forget_bias=forget_bias)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        seq, y = first_token_batch(batch, length, generator=gen)
        loss = nn.functional.cross_entropy(model(seq), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    seq, y = first_token_batch(1000, length, generator=torch.Generator().manual_seed(seed + 1))
    with torch.no_grad():
        acc = (model(seq).argmax(1) == y).float().mean().item()
    return model, acc


def gradient_to_first_input(kind: str, length: int, seed: int = 0, hidden: int = 32,
                            forget_bias: float | None = None) -> float:
    """Norm of the gradient of sum(h_T) with respect to x_1, for a freshly initialized layer."""
    torch.manual_seed(seed)
    rnn = SequenceClassifier(kind, hidden=hidden, forget_bias=forget_bias).rnn
    x = torch.randn(1, length, hidden, requires_grad=True)
    out, _ = rnn(x)
    out[0, -1].sum().backward()
    return x.grad[0, 0].norm().item()

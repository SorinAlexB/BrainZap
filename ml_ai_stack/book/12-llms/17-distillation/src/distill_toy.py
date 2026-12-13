"""Knowledge distillation, chapter 12.17: soft targets, temperature, sequence-level distillation.

Two toy settings. Classification: a large and a small MLP on the scikit-learn digits.
Language modelling: a count-based character n-gram teacher and a small neural student.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------


def soft_probs(logits: torch.Tensor, T: float) -> torch.Tensor:
    """softmax(logits / T) over the last dimension."""
    return torch.softmax(logits / T, dim=-1)


def kl_soft(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float) -> torch.Tensor:
    """Mean over the batch of KL( softmax(teacher/T) || softmax(student/T) )."""
    p = soft_probs(teacher_logits, T)
    return (p * (torch.log(p.clamp_min(1e-30)) - F.log_softmax(student_logits / T, dim=-1))).sum(-1).mean()


def soft_cross_entropy(student_logits: torch.Tensor, teacher_logits: torch.Tensor, T: float) -> torch.Tensor:
    """Mean over the batch of the cross-entropy H(softmax(teacher/T), softmax(student/T)) = KL + teacher entropy."""
    p = soft_probs(teacher_logits, T)
    return -(p * F.log_softmax(student_logits / T, dim=-1)).sum(-1).mean()


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor | None,
                      T: float = 2.0, alpha: float = 0.5) -> torch.Tensor:
    """Hinton et al. (2015): alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * CE(labels, student).

    With labels=None only the soft term is used (alpha is ignored)."""
    soft = T * T * kl_soft(student_logits, teacher_logits, T)
    if labels is None:
        return soft
    return alpha * soft + (1 - alpha) * F.cross_entropy(student_logits, labels)


# ----------------------------------------------------------------------------
# Classification models
# ----------------------------------------------------------------------------


def make_mlp(n_in: int, hidden: tuple[int, ...], n_out: int, seed: int = 0) -> nn.Sequential:
    """A ReLU MLP; seeded so that teacher and student are reproducible."""
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    prev = n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


def fit_classifier(model: nn.Module, x: torch.Tensor, loss_fn, epochs: int = 100, lr: float = 3e-3,
                   batch: int = 64, seed: int = 0) -> list[float]:
    """Mini-batch Adam. `loss_fn(logits, index)` receives the logits and the indices of the batch rows."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        total = 0.0
        for i in range(0, len(x), batch):
            ix = perm[i:i + batch]
            loss = loss_fn(model(x[ix]), ix)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(ix)
        hist.append(total / len(x))
    return hist


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return (model(x).argmax(-1) == y).float().mean().item()


# ----------------------------------------------------------------------------
# Character language models: teacher, student, sequence-level data
# ----------------------------------------------------------------------------


class CharLM(nn.Module):
    """Neural character LM: embeds the previous `context` characters, concatenates them and applies a
    one-hidden-layer MLP. The teacher and the student of the chapter are two sizes of this class."""

    def __init__(self, vocab: int, context: int = 8, d_emb: int = 8, hidden: int = 48, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.vocab, self.context = vocab, context
        self.emb = nn.Embedding(vocab, d_emb)
        self.mlp = nn.Sequential(nn.Linear(context * d_emb, hidden), nn.ReLU(), nn.Linear(hidden, vocab))

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.emb(ctx).flatten(1))


@torch.no_grad()
def generate_streams(model: CharLM, prompts: np.ndarray, length: int, seed: int = 0, greedy: bool = False,
                     temperature: float = 1.0) -> np.ndarray:
    """Continue every row of `prompts` (shape (S, context)) by `length` characters, all streams in parallel.
    Returns an array of shape (S, context + length). Greedy takes the arg-max; otherwise sample at `temperature`."""
    g = torch.Generator().manual_seed(seed)
    seq = torch.tensor(prompts)
    for _ in range(length):
        logits = model(seq[:, -model.context:])
        if greedy:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=g)
        seq = torch.cat([seq, nxt], dim=1)
    return seq.numpy()


def context_matrix(seq: np.ndarray, context: int) -> np.ndarray:
    """All windows of `context` characters followed by their next character: (inputs (N, context), targets (N,))."""
    n = len(seq) - context
    return np.stack([seq[j:j + n] for j in range(context)], axis=1), seq[context:]


def train_char_student(model: CharLM, inputs: np.ndarray, hard: np.ndarray | None, soft: np.ndarray | None,
                       steps: int = 1500, batch: int = 512, lr: float = 5e-3, seed: int = 0) -> list[float]:
    """Train on hard next-character labels (cross-entropy), soft teacher distributions (KL), or both summed.

    `soft` rows are probability vectors (the teacher's next-character distribution for each input row)."""
    x = torch.tensor(inputs)
    h = None if hard is None else torch.tensor(hard)
    s = None if soft is None else torch.tensor(soft, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for _ in range(steps):
        ix = torch.randint(0, len(x), (batch,), generator=g)
        logits = model(x[ix])
        logq = F.log_softmax(logits, -1)
        loss = torch.zeros(())
        if h is not None:
            loss = loss + F.nll_loss(logq, h[ix])
        if s is not None:
            loss = loss + (s[ix] * (torch.log(s[ix].clamp_min(1e-12)) - logq)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    return hist


@torch.no_grad()
def student_probs(model: CharLM, inputs: np.ndarray) -> np.ndarray:
    return torch.softmax(model(torch.tensor(inputs)), -1).numpy()


def mean_nll(probs: np.ndarray, targets: np.ndarray) -> float:
    """Average negative log-likelihood (nats) of the targets under the rows of probs."""
    return float(-np.log(probs[np.arange(len(targets)), targets].clip(1e-12)).mean())


def mean_kl(p: np.ndarray, q: np.ndarray) -> float:
    """Average KL(p || q) over rows (nats)."""
    return float((p * (np.log(p.clip(1e-12)) - np.log(q.clip(1e-12)))).sum(1).mean())


def entropy(p: np.ndarray) -> float:
    """Average entropy of the rows of p (nats)."""
    return float(-(p * np.log(p.clip(1e-12))).sum(1).mean())


def greedy_match(student: CharLM, teacher: CharLM, prompts: np.ndarray, length: int) -> tuple[float, float]:
    """Run both models greedily from the same prompts. Returns (fraction of identical characters,
    mean number of leading characters that agree before the first difference) over `length` characters."""
    s = generate_streams(student, prompts, length, greedy=True)[:, student.context:]
    t = generate_streams(teacher, prompts, length, greedy=True)[:, teacher.context:]
    same = s == t
    first_diff = np.where(same.all(1), length, same.argmin(1))
    return float(same.mean()), float(first_diff.mean())

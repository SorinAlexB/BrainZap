"""What perplexity can and cannot tell you (chapter 12.19, Step 10).

Uses the 12.7 character GPT. Per-document perplexity, loss by position, and an instruction-style
fine-tune that raises perplexity on raw text.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Sequence

_GPT_SRC = Path(__file__).resolve().parents[2] / "07-gpt-from-scratch" / "src"
if str(_GPT_SRC) not in sys.path:
    sys.path.append(str(_GPT_SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from gpt_scratch import GPT, CharTokenizer, GPTConfig, train_gpt  # noqa: E402,F401


@torch.no_grad()
def doc_nlls(model: GPT, tok: CharTokenizer, doc: str) -> list[float]:
    """Negative log-likelihood (nats) of every character after the first, in one window of the model."""
    ids = torch.tensor([tok.encode(doc)[: model.cfg.context_length + 1]])
    logits, _ = model(ids[:, :-1])
    return F.cross_entropy(logits[0], ids[0, 1:], reduction="none").tolist()


def doc_perplexity(model: GPT, tok: CharTokenizer, doc: str) -> float:
    nll = doc_nlls(model, tok, doc)
    return math.exp(sum(nll) / len(nll))


@torch.no_grad()
def nll_given_context(model: GPT, data: torch.Tensor, context: int, n_windows: int = 400, seed: int = 0) -> float:
    """Mean NLL (nats) of one character that is shown exactly `context` characters of history."""
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(0, len(data) - context - 1, (n_windows,), generator=g)
    x = torch.stack([data[i:i + context] for i in ix])
    y = data[ix + context]
    logits, _ = model(x)
    return F.cross_entropy(logits[:, -1], y).item()


def instruction_text(n: int, seed: int = 0) -> str:
    """Instruction-formatted examples (task, input, output) over a-h, written with characters the Shakespeare text has."""
    rng = random.Random(seed)
    tasks = {"reverse": lambda s: s[::-1], "upper": lambda s: s.upper(), "sort": lambda s: "".join(sorted(s)),
             "first": lambda s: s[0]}
    out = []
    for _ in range(n):
        name = rng.choice(sorted(tasks))
        s = "".join(rng.choice("abcdefgh") for _ in range(rng.randint(3, 6)))
        out.append(f"task: {name}\ninput: {s}\noutput: {tasks[name](s)}\n\n")
    return "".join(out)


def gibberish(length: int, alphabet: str, rng: random.Random) -> str:
    return "".join(rng.choice(alphabet) for _ in range(length))


def plant_documents(text: str, docs: Sequence[str], copies: int, seed: int = 0) -> str:
    """Insert `copies` copies of each doc, each on its own line, at random line positions of text."""
    rng = random.Random(seed)
    lines = text.split("\n")
    for d in docs:
        for _ in range(copies):
            lines.insert(rng.randrange(len(lines) + 1), d.replace("\n", " "))
    return "\n".join(lines)


def split_documents(text: str, length: int = 64) -> list[str]:
    """Non-overlapping documents of `length` characters."""
    return [text[i:i + length] for i in range(0, len(text) - length + 1, length)]

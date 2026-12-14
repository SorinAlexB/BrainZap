"""Prompt-loss weighting, template mismatch and few-shot-to-SFT conversion (chapter 12.12, Step 7)."""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from sft import EOS, IGNORE, PAD, Example, SFTTokenizer, format_prompt


def build_weighted(tok: SFTTokenizer, ex: Example, prompt_weight: float) -> tuple[list[int], list[int], list[float]]:
    """Inputs, labels (never masked) and a per-label weight: prompt targets get `prompt_weight`, response targets 1."""
    prompt = tok.encode(format_prompt(ex))
    ids = prompt + tok.encode(ex.output) + [EOS]
    weights = [prompt_weight] * (len(prompt) - 1) + [1.0] * (len(ids) - len(prompt))
    return ids[:-1], ids[1:], weights


def collate_weighted(batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad inputs with <pad>, labels with <pad> and weights with 0 so padding never counts."""
    T = max(len(x) for x, _, _ in batch)
    X = torch.full((len(batch), T), PAD, dtype=torch.long)
    Y = torch.full((len(batch), T), PAD, dtype=torch.long)
    W = torch.zeros(len(batch), T)
    for i, (x, y, w) in enumerate(batch):
        X[i, :len(x)], Y[i, :len(y)], W[i, :len(w)] = torch.tensor(x), torch.tensor(y), torch.tensor(w)
    return X, Y, W


def weighted_lm_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """sum(weight * cross-entropy) / sum(weight): the masked loss at weight 0, the plain mean at weight 1."""
    ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(weights)
    return (ce * weights).sum() / weights.sum()


def train_weighted(model, tok: SFTTokenizer, data: list[Example], prompt_weight: float, steps: int,
                   batch_size: int = 32, lr: float = 3e-3, seed: int = 0) -> None:
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        X, Y, W = collate_weighted([build_weighted(tok, rng.choice(data), prompt_weight) for _ in range(batch_size)])
        loss = weighted_lm_loss(model(X), Y, W)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()


@torch.no_grad()
def respond_with_prompt(model, tok: SFTTokenizer, prompt: str, max_new: int = 10) -> str:
    """Greedy answer to an arbitrary prompt string, stopping at <eos>."""
    ids = tok.encode(prompt)
    start = len(ids)
    for _ in range(max_new):
        nxt = int(model(torch.tensor([ids]))[0, -1].argmax())
        ids.append(nxt)
        if nxt == EOS:
            break
    return tok.decode(ids[start:])


def exact_match_with_template(model, tok: SFTTokenizer, data: list[Example], template) -> float:
    """Exact-match accuracy when the prompt is built by `template(example)`."""
    return sum(respond_with_prompt(model, tok, template(e)) == e.output for e in data) / len(data)


def template_no_trailing_space(ex: Example) -> str:
    """The training template with its final space removed: a one-character mismatch."""
    return format_prompt(ex).rstrip(" ")


def few_shot_prompt(shots: list[Example], ex: Example) -> str:
    """A prompt with worked examples in front: each shot is a full prompt, its answer and a blank line."""
    return "".join(format_prompt(s) + s.output + "\n\n" for s in shots) + format_prompt(ex)


def prompt_tokens(tok: SFTTokenizer, prompt: str) -> int:
    return len(tok.encode(prompt))

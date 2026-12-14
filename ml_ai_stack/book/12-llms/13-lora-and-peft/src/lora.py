"""LoRA (low-rank adaptation) from scratch (chapter 12.13).

A LoRALinear keeps a frozen weight W (out x in) and learns a low-rank update
delta W = (alpha / r) * B @ A, with A (r x in) and B (out x r). B starts at
zero, so the adapted layer starts out identical to the original.
"""
from __future__ import annotations

import math
import random

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """y = x W^T + b + (alpha / r) * x A^T B^T, with W and b frozen."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        if r < 1:
            raise ValueError("rank r must be >= 1")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha = r, alpha
        self.scaling = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))   # same init as nn.Linear and the peft library

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scaling

    def delta_weight(self) -> torch.Tensor:
        """The update (alpha / r) * B @ A, same shape as the base weight."""
        return self.scaling * (self.B @ self.A)

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """A plain nn.Linear with weight W + (alpha / r) B A: no extra cost at inference."""
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        out.weight.copy_(self.base.weight + self.delta_weight())
        if self.base.bias is not None:
            out.bias.copy_(self.base.bias)
        return out


def apply_lora(model: nn.Module, r: int, alpha: float, targets: tuple[str, ...]) -> nn.Module:
    """Freeze every parameter of model, then wrap each nn.Linear whose attribute name is in targets."""
    for p in model.parameters():
        p.requires_grad_(False)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(module, name, LoRALinear(child, r, alpha))
    return model


def merge_lora(model: nn.Module) -> nn.Module:
    """Replace every LoRALinear by its merged nn.Linear (in place)."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged())
    return model


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


ANIMALS = ["fox", "dog", "cat", "owl", "hen", "pig", "cow", "bee"]
ADJECTIVES = ["red", "old", "shy", "big", "wise", "lazy", "small", "quick"]
VERBS = ["sees", "helps", "chases", "finds", "fears", "follows", "calls", "meets"]
PLACES = ["in the wood", "by the river", "on the hill", "at the farm", "near the barn"]


def make_fable_corpus(n_sentences: int, seed: int) -> str:
    """Simple templated sentences, a 'new domain' for a model pretrained on Shakespeare."""
    rng = random.Random(seed)
    lines = []
    for _ in range(n_sentences):
        a, b = rng.sample(ANIMALS, 2)
        lines.append(f"the {rng.choice(ADJECTIVES)} {a} {rng.choice(VERBS)} the "
                     f"{rng.choice(ADJECTIVES)} {b} {rng.choice(PLACES)}.\n")
    return "".join(lines)

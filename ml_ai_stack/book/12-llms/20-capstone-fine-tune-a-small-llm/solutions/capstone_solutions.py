"""Reference solutions for the chapter 12.20 exercises.

Exercise 4 (written part). Putting LoRA only on `qkv` and `proj` (attention) leaves the MLP matrices
`fc1` and `fc2` frozen. Those hold most of a block's weights (8 d^2 of the 12 d^2 in a block), so fewer
parameters can move; in this chapter's setting the attention-only adapter is expected to fit the task
less well at equal rank. The point of the exercise is to measure it, not to trust the expectation.

Exercise 5 (written part). A paired bootstrap resamples the TEST EXAMPLES, not the models: both models are
scored on the same resampled set, so the noise that comes from which examples were drawn cancels in the
difference. If the 95% interval of (accuracy_A - accuracy_B) excludes 0, the gap is unlikely to be a sampling
accident of this test set. It says nothing about seed-to-seed variation in training, which needs several runs.
"""
from __future__ import annotations

import math
import random

import torch

from capstone_llm import LoRALinear, Example, Tokenizer, respond_all


# Exercise 1 -------------------------------------------------------------------

def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (better than the normal approximation near 0 and 1)."""
    if n <= 0 or not 0 <= hits <= n:
        raise ValueError("need 0 <= hits <= n and n > 0")
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


# Exercise 2 -------------------------------------------------------------------

def failures(model, tok: Tokenizer, data: list[Example], limit: int = 10) -> list[tuple[str, str, str]]:
    """Up to `limit` (input as text, expected, got) triples the model gets wrong, in data order."""
    answers = respond_all(model, tok, data)
    wrong = [(f"{ex.task} {ex.text}", ex.output, got) for ex, got in zip(data, answers) if got != ex.output]
    return wrong[:limit]


def accuracy_by_length(model, tok: Tokenizer, data: list[Example]) -> dict[int, float]:
    """Exact-match accuracy grouped by the length of the digit string."""
    answers = respond_all(model, tok, data)
    hits: dict[int, list[bool]] = {}
    for ex, got in zip(data, answers):
        hits.setdefault(len(ex.text), []).append(got == ex.output)
    return {k: sum(v) / len(v) for k, v in sorted(hits.items())}


# Exercise 3 -------------------------------------------------------------------

@torch.no_grad()
def merge_lora_layers(model: torch.nn.Module) -> torch.nn.Module:
    """Replace every LoRALinear by a plain nn.Linear with weight W + (alpha / r) B A, in place."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                merged = torch.nn.Linear(child.base.in_features, child.base.out_features)
                merged.weight.copy_(child.base.weight + child.scaling * child.B @ child.A)
                merged.bias.copy_(child.base.bias)
                setattr(module, name, merged)
    return model


# Exercise 5 -------------------------------------------------------------------

def paired_bootstrap(correct_a: list[bool], correct_b: list[bool], n_boot: int = 2000,
                     seed: int = 0) -> tuple[float, float, float]:
    """(observed accuracy difference A - B, 2.5th and 97.5th percentile of the bootstrap difference)."""
    if len(correct_a) != len(correct_b) or not correct_a:
        raise ValueError("need two non-empty lists of the same length")
    n = len(correct_a)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(correct_a[i] - correct_b[i] for i in idx) / n)
    diffs.sort()
    observed = (sum(correct_a) - sum(correct_b)) / n
    return observed, diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]


# Exercise 4 -------------------------------------------------------------------

PLACEMENTS = {"attention (qkv, proj)": ("qkv", "proj"), "mlp (fc1, fc2)": ("fc1", "fc2"),
              "all four": ("qkv", "proj", "fc1", "fc2")}


def adapter_placement_counts(model: torch.nn.Module, r: int = 8, alpha: float = 16) -> dict[str, int]:
    """Exercise 4 (counting part). Trainable parameters of a rank-r adapter for each placement, on a copy of `model`.

    For the chapter's model (d = 64, 2 layers, r = 8) these are 6,144, 10,240 and 16,384; training the three models
    and comparing their exact match is the experiment the exercise asks for.
    """
    import copy

    from capstone_llm import add_lora, count_parameters

    return {name: count_parameters(add_lora(copy.deepcopy(model), r, alpha, targets), trainable_only=True)
            for name, targets in PLACEMENTS.items()}

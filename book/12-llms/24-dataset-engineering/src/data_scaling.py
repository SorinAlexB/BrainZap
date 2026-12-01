"""How much data is enough: learning curves, power-law fits and task coverage (chapter 12.24, Step 8)."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

_SFT = Path(__file__).resolve().parents[2] / "12-instruction-tuning" / "src"
if str(_SFT) not in sys.path:
    sys.path.append(str(_SFT))
from sft import (TASKS, Example, SFTTokenizer, build_example, collate, exact_match_by_task, make_dataset,  # noqa: E402
                 masked_lm_loss, train_sft)
from sft_gpt import GPTConfig, TinyGPT  # noqa: E402

TOK = SFTTokenizer()


def fine_tune(examples: list[Example], steps: int = 300, seed: int = 0, lr: float = 3e-3) -> TinyGPT:
    """A fresh 2-layer character GPT trained with SFT on the examples (full fine-tuning, from random weights: the toy
    stands in for the 'small data, fixed number of updates' regime)."""
    torch.manual_seed(seed)
    model = TinyGPT(GPTConfig(vocab_size=TOK.vocab_size, block_size=48))
    train_sft(model, TOK, examples, steps=steps, lr=lr, seed=seed)
    return model


@torch.no_grad()
def response_loss(model: TinyGPT, test: list[Example]) -> float:
    """Mean cross-entropy on the response tokens (and the end token) of the test examples."""
    X, Y = collate([build_example(TOK, e) for e in test])
    return masked_lm_loss(model(X), Y).item()


def mean_exact_match(model: TinyGPT, test: list[Example]) -> float:
    per = exact_match_by_task(model, TOK, test)
    return sum(per.values()) / len(per)


def learning_curve(train: list[Example], test: list[Example], sizes: list[int], steps: int = 300) -> list[dict[str, float]]:
    rows = []
    for n in sizes:
        m = fine_tune(train[:n], steps=steps)
        rows.append({"n": n, "loss": response_loss(m, test), "exact_match": mean_exact_match(m, test)})
    return rows


def fit_power_law(ns: list[float], values: list[float]) -> tuple[float, float]:
    """Least-squares fit of value = a * n^(-b) in log-log space. Returns (a, b)."""
    slope, intercept = np.polyfit(np.log(ns), np.log(values), 1)
    return float(math.exp(intercept)), float(-slope)


def predict_power_law(a: float, b: float, n: float) -> float:
    return a * n ** (-b)


def samples_for_target(a: float, b: float, target: float) -> float:
    """The n at which a * n^(-b) reaches `target` (solve a n^-b = target)."""
    return (a / target) ** (1.0 / b)


def task_mix(budget: int, tasks: list[str], seed: int = 0) -> list[Example]:
    """`budget` examples drawn only from the listed tasks, in equal shares."""
    pool = [e for e in make_dataset(20 * budget, seed + 77) if e.task in tasks]
    per = budget // len(tasks)
    out: list[Example] = []
    for t in tasks:
        out += [e for e in pool if e.task == t][:per]
    random.Random(seed).shuffle(out)
    return out

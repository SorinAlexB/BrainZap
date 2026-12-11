"""Log-likelihood multiple-choice scoring and benchmark aggregation (chapter 12.19, Step 8)."""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Callable, Sequence

_GPT_SRC = Path(__file__).resolve().parents[2] / "07-gpt-from-scratch" / "src"
if str(_GPT_SRC) not in sys.path:
    sys.path.append(str(_GPT_SRC))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from gpt_scratch import GPT, CharTokenizer, GPTConfig, train_gpt  # noqa: E402,F401

FACTS = [("the animal that barks is the", "dog"), ("the animal that purrs is the", "cat"),
         ("the animal that moos is the", "cow"), ("the animal that neighs is the", "horse"),
         ("the largest land animal is the", "elephant"), ("the tallest animal is the", "giraffe"),
         ("the animal with a trunk is the", "elephant"), ("the animal that hops is the", "kangaroo"),
         ("the animal that oinks is the", "pig"), ("the animal that quacks is the", "duck"),
         ("the river animal is the", "hippopotamus"), ("the animal with stripes is the", "zebra"),
         ("the animal that bleats is the", "goat"), ("the animal that crows is the", "rooster"),
         ("the flying animal is the", "bat"), ("the slowest animal is the", "tortoise")]
ANSWERS = sorted({a for _, a in FACTS})


def facts_corpus(n: int = 1500, seed: int = 0) -> str:
    rng = random.Random(seed)
    return " ".join(f"{p} {a}." for p, a in rng.choices(FACTS, k=n))


def make_items(n: int, seed: int = 1, n_choices: int = 4) -> list[tuple[str, list[str], int]]:
    """Multiple-choice items (prompt, choices, index of the gold choice). Distractors are the answers of other facts;
    every choice ends with the full stop that the training text puts after an answer."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        prompt, gold = rng.choice(FACTS)
        choices = rng.sample([a for a in ANSWERS if a != gold], n_choices - 1) + [gold]
        rng.shuffle(choices)
        out.append((prompt + " ", [c + "." for c in choices], choices.index(gold)))
    return out


@torch.no_grad()
def continuation_logprob(model: GPT, tok: CharTokenizer, prompt: str, continuation: str) -> float:
    """Sum of log P(character | everything before it) over the characters of `continuation` given `prompt`."""
    model.eval()
    ids = torch.tensor([tok.encode(prompt + continuation)])
    logp = F.log_softmax(model(ids[:, :-1])[0][0], dim=-1)
    targets = ids[0, 1:]
    start = len(prompt) - 1
    return float(sum(logp[start + i, targets[start + i]].item() for i in range(len(continuation))))


def pick(scores: Sequence[float], lengths: Sequence[int], normalise: bool) -> int:
    """Index of the best choice: highest total log-probability (acc), or highest log-probability per character
    (acc_norm, which removes the advantage short choices have in a sum)."""
    vals = [s / l if normalise else s for s, l in zip(scores, lengths)]
    return int(np.argmax(vals))


def evaluate_mc(score_fn: Callable[[str, str], float], items: Sequence[tuple[str, list[str], int]]) -> dict[str, float]:
    """acc and acc_norm over items; `score_fn(prompt, choice)` returns the total log-probability of the choice."""
    acc = accn = 0
    for prompt, choices, gold in items:
        scores = [score_fn(prompt, c) for c in choices]
        lengths = [len(c) for c in choices]
        acc += pick(scores, lengths, False) == gold
        accn += pick(scores, lengths, True) == gold
    return {"acc": acc / len(items), "acc_norm": accn / len(items)}


def mean_rank(scores: np.ndarray) -> np.ndarray:
    """Average rank of each model (row) over benchmarks (columns); rank 1 is best, ties share the mean rank."""
    from scipy.stats import rankdata
    ranks = np.vstack([rankdata(-scores[:, j]) for j in range(scores.shape[1])]).T
    return ranks.mean(1)

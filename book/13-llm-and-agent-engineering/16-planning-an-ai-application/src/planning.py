"""Planning an AI application: automation stage, the last mile, and what to fix with what (chapter 13.16)."""
from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

_BOOK = Path(__file__).resolve().parents[2]
for _p in (_BOOK / "01-prompting" / "src", _BOOK / "04-retrieval-augmented-generation" / "src"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
from prompting import wilson_interval  # noqa: E402
from rag_pipeline import (IDK, FakeReader, TfidfRetriever, build_messages, chunk_by_paragraph,  # noqa: E402
                          load_handbook, load_questions, normalize)

# ------------------------------------------------------------------ (a) crawl, walk, run

STAGES = ("crawl", "walk", "run")


def automation_stage(acceptance_rate: float, walk_at: float = 0.6, run_at: float = 0.9) -> str:
    """The automation stage a measured acceptance rate supports: below `walk_at` the assistant only suggests to a human
    (crawl); from `walk_at` it may act on low-risk cases with human review (walk); from `run_at` it acts alone (run)."""
    return "run" if acceptance_rate >= run_at else "walk" if acceptance_rate >= walk_at else "crawl"


def simulate_acceptance_log(n: int, true_rate: float, seed: int = 0) -> list[bool]:
    """Whether a human accepted each of n AI suggestions."""
    rng = random.Random(seed)
    return [rng.random() < true_rate for _ in range(n)]


def stage_with_interval(log: list[bool], walk_at: float = 0.6, run_at: float = 0.9) -> tuple[str, str, tuple[float, float]]:
    """(stage by point estimate, stage by the lower end of the Wilson interval, the interval). The second is the
    decision to take: you move up only when even the pessimistic reading of the data supports the stage."""
    k, n = sum(log), len(log)
    lo, hi = wilson_interval(k, n)
    return automation_stage(k / n, walk_at, run_at), automation_stage(lo, walk_at, run_at), (lo, hi)


# ------------------------------------------------------------------ (b) the last mile

def steps_to_reach(start_accuracy: float, target_accuracy: float, fix_fraction: float) -> int:
    """Rounds of fixing needed when each round removes `fix_fraction` of the remaining errors: the smallest k with
    (1 - start) (1 - f)^k <= 1 - target."""
    if target_accuracy <= start_accuracy:
        return 0
    return math.ceil(math.log((1 - target_accuracy) / (1 - start_accuracy)) / math.log(1 - fix_fraction) - 1e-12)


def simulate_last_mile(n_cases: int, start_accuracy: float, fix_fraction: float, rounds: int, seed: int = 0) -> list[float]:
    """Accuracy after each round when every remaining failure is independently fixed with probability fix_fraction."""
    rng = random.Random(seed)
    failing = int(round((1 - start_accuracy) * n_cases))
    out = [1 - failing / n_cases]
    for _ in range(rounds):
        failing = sum(rng.random() >= fix_fraction for _ in range(failing))
        out.append(1 - failing / n_cases)
    return out


# ------------------------------------------------------------------ (c) information or behaviour?

GENERAL_KNOWLEDGE = {                       # facts the base model already knows; the task wants a bare lowercase word
    "Which planet is known as the red planet?": "mars",
    "What is the capital of France?": "paris",
    "Which gas do plants absorb from the air?": "carbon dioxide",
    "What is the largest ocean on Earth?": "pacific",
    "Which metal is liquid at room temperature?": "mercury",
    "What is the chemical symbol for gold?": "au",
    "Which organ pumps blood around the body?": "heart",
    "What is the opposite of north?": "south",
}


class FakeAssistant:
    """A deterministic stand-in for a chat model, with two switches.

    Knowledge: it knows GENERAL_KNOWLEDGE but nothing about the handbook (private information); with retrieval it
    answers handbook questions by reading the sources (the 13.4 FakeReader), without it it abstains.
    Behaviour: by default it answers in a sentence ('The answer is Mars.'); once `finetuned` it follows the required
    format (the bare lowercase answer). Fine-tuning here changes behaviour only; it adds no facts."""

    def __init__(self, finetuned: bool = False) -> None:
        self.finetuned = finetuned
        self.reader = FakeReader()

    def __call__(self, question: str, retriever: TfidfRetriever | None = None, k: int = 3) -> str:
        if question in GENERAL_KNOWLEDGE:
            ans = GENERAL_KNOWLEDGE[question]
            return ans if self.finetuned else f"The answer is {ans.capitalize()}."
        hits = retriever.retrieve(question, k) if retriever is not None else []
        return self.reader(build_messages(question, hits))


def diagnose_failure(output: str, gold: str) -> str | None:
    """None when the output is exactly the gold answer; 'behaviour' when it contains the gold answer in the wrong form
    (the model knew; it did not follow the required format); otherwise 'information' (the content is missing)."""
    if normalize(output) == normalize(gold):
        return None
    return "behaviour" if normalize(gold) in normalize(output) else "information"


@dataclass
class Item:
    question: str
    gold: str
    kind: str           # 'information' (answer lives in the handbook) or 'format' (known fact, strict format)
    strict: bool        # True: the output must equal the gold answer; False: it must contain it


def make_items(n_handbook: int = 20) -> list[Item]:
    items = [Item(q["q"], q["answer"], "information", False) for q in load_questions() if q["answer"] is not None][:n_handbook]
    items += [Item(q, a, "format", True) for q, a in GENERAL_KNOWLEDGE.items()]
    return items


def is_correct(item: Item, output: str) -> bool:
    return normalize(output) == normalize(item.gold) if item.strict else normalize(item.gold) in normalize(output)


def build_retriever() -> TfidfRetriever:
    chunks = [c for d in load_handbook() for c in chunk_by_paragraph(d)]
    return TfidfRetriever(chunks)


def two_by_two(items: list[Item]) -> dict[str, dict[str, float]]:
    """Accuracy per item kind for: base, + RAG, + fine-tuning, both."""
    retriever = build_retriever()
    configs = {"base": (False, None), "+ RAG": (False, retriever), "+ finetune": (True, None), "both": (True, retriever)}
    table: dict[str, dict[str, float]] = {}
    for name, (ft, ret) in configs.items():
        model = FakeAssistant(finetuned=ft)
        table[name] = {}
        for kind in ("information", "format"):
            sub = [it for it in items if it.kind == kind]
            table[name][kind] = sum(is_correct(it, model(it.question, ret)) for it in sub) / len(sub)
    return table


# ------------------------------------------------------------------ go / no-go against thresholds

def usefulness_check(measured: dict[str, float], thresholds: dict[str, tuple[str, float]]) -> dict[str, bool]:
    """Compare measured values with thresholds of the form {metric: ('min' | 'max', value)}."""
    return {m: (measured[m] >= v if kind == "min" else measured[m] <= v) for m, (kind, v) in thresholds.items()}

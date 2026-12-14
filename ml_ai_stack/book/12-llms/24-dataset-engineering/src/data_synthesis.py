"""Synthetic instruction data: templates, counterfactual swaps, Self-Instruct, Evol-style rewriting, instruction
back-translation and verification (chapter 12.24, Steps 5 and 6).

Everything is built on the toy task grammar of chapter 12.12 (reverse, upper, sort, first on a short string), so
every generated example has a known right answer and the generators can be tested.
"""
from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

_SFT = Path(__file__).resolve().parents[2] / "12-instruction-tuning" / "src"
_EVAL = Path(__file__).resolve().parents[2] / "19-evaluating-llms" / "src"
for _p in (_SFT, _EVAL):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
from judge_bias import cohen_kappa  # noqa: E402
from sft import LETTERS, TASKS  # noqa: E402
from text_overlap_metrics import rouge_l  # noqa: E402

# ------------------------------------------------------------------ templates and counterfactual swaps

SWAP_PAIRS = [("he", "she"), ("his", "her"), ("man", "woman"), ("father", "mother"), ("john", "mary"), ("mr", "ms")]
_SWAP = {a: b for a, b in SWAP_PAIRS} | {b: a for a, b in SWAP_PAIRS}


def counterfactual_swap(text: str) -> str:
    """Swap the gendered words of a text (he/she, his/her, man/woman, ...), keeping capitalisation. It is a coarse
    rule: 'her' is both possessive and objective, and the table maps it to 'his' only."""
    out = []
    for w in text.split():
        core = w.strip(".,;:!?")
        low = core.lower()
        if low in _SWAP:
            new = _SWAP[low]
            new = new.capitalize() if core[:1].isupper() else new
            w = w.replace(core, new)
        out.append(w)
    return " ".join(out)


PROFESSIONS = ["doctor", "nurse", "engineer", "teacher"]


def skewed_sentences(n: int = 400, seed: int = 0) -> list[str]:
    """Profession sentences with a stereotyped pronoun: doctors and engineers are 'he' 90 percent of the time,
    nurses and teachers 'she' 90 percent."""
    rng = random.Random(seed)
    male = {"doctor", "engineer"}
    out = []
    for _ in range(n):
        p = rng.choice(PROFESSIONS)
        likely = "he" if p in male else "she"
        pron = likely if rng.random() < 0.9 else ("she" if likely == "he" else "he")
        poss = "his" if pron == "he" else "her"
        out.append(f"The {p} said that {pron} would bring {poss} notes.")
    return out


def pronoun_share(sentences: list[str], profession: str) -> float:
    """Share of the sentences mentioning `profession` that use 'he'."""
    rel = [s for s in sentences if profession in s]
    return sum(" he " in s for s in rel) / len(rel) if rel else 0.0


# ------------------------------------------------------------------ Self-Instruct

OPENERS = ["Please", "Could you", "Your job is to", "Kindly", "I need you to", ""]
VERBS = {"reverse": ["reverse", "write backwards", "flip around"], "upper": ["uppercase", "convert to capital letters", "shout"],
         "sort": ["sort alphabetically", "put in alphabetical order", "order by letter"],
         "first": ["extract the first letter of", "return the initial character of", "give the opening letter of"]}
OBJECTS = ["the string I give you", "the text below", "this word", "the following letters"]


def instruction_task(text: str) -> str:
    """Which task an instruction asks for, found by its verb phrase (the 'oracle' used to score the pool)."""
    low = text.lower()
    for t, verbs in VERBS.items():
        if any(v in low for v in verbs):
            return t
    return "unknown"


class ToyTeacher:
    """Stands in for a strong model. Given a few seed instructions it writes a new one; a share `copy_rate` of the
    time it only lightly rewords one of the seeds (the failure Self-Instruct's similarity filter exists for)."""

    def __init__(self, copy_rate: float = 0.5, error_rate: float = 0.1, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.copy_rate = copy_rate
        self.error_rate = error_rate

    def propose(self, seeds: list[str]) -> str:
        if self.rng.random() < self.copy_rate:
            s = self.rng.choice(seeds).split()
            if self.rng.random() < 0.5 and len(s) > 3:
                s.pop(self.rng.randrange(len(s)))
            return " ".join(s)
        opener = self.rng.choice(OPENERS)
        verb = self.rng.choice(VERBS[self.rng.choice(sorted(VERBS))])
        text = f"{opener} {verb} {self.rng.choice(OBJECTS)}.".strip()
        return text[0].upper() + text[1:]

    def answer(self, instruction: str, x: str) -> str:
        """Run the task the instruction asks for; with probability error_rate answer with another task's output."""
        task = instruction_task(instruction)
        if task == "unknown":
            return ""
        if self.rng.random() < self.error_rate:
            task = self.rng.choice([t for t in sorted(TASKS) if t != task])
        return TASKS[task](x)


def max_rouge_to_pool(text: str, pool: list[str]) -> float:
    cand = text.lower().split()
    return max((rouge_l(cand, p.lower().split())["f"] for p in pool), default=0.0)


def self_instruct(seeds: list[str], n_rounds: int, teacher: ToyTeacher, threshold: float = 0.7, n_shots: int = 3,
                  use_filter: bool = True) -> tuple[list[str], dict[str, int]]:
    """Grow an instruction pool: each round, show the teacher `n_shots` random pool members, take its proposal,
    and add it unless its best ROUGE-L F score against the pool is at least `threshold`. Returns the pool and counts."""
    pool = list(seeds)
    stats = {"proposed": 0, "rejected": 0}
    for _ in range(n_rounds):
        prop = teacher.propose(teacher.rng.sample(pool, min(n_shots, len(pool))))
        stats["proposed"] += 1
        if use_filter and max_rouge_to_pool(prop, pool) >= threshold:
            stats["rejected"] += 1
            continue
        pool.append(prop)
    return pool, stats


def pool_diversity(pool: list[str]) -> float:
    """Mean over pool members of 1 - (max ROUGE-L F against the others): high when no two are near-copies."""
    vals = []
    for i, p in enumerate(pool):
        others = pool[:i] + pool[i + 1:]
        vals.append(1.0 - max_rouge_to_pool(p, others))
    return sum(vals) / len(vals)


# ------------------------------------------------------------------ Evol-style rewriting

@dataclass(frozen=True)
class Spec:
    """An instruction in the toy grammar: apply `tasks` in order to `x`, then keep only the first `limit` characters."""
    tasks: tuple[str, ...]
    x: str
    limit: int | None = None

    def answer(self) -> str:
        s = self.x
        for t in self.tasks:
            s = TASKS[t](s)
        return s[:self.limit] if self.limit is not None else s

    def render(self) -> str:
        steps = " and then ".join(VERBS[t][0] for t in self.tasks)
        text = f"{steps.capitalize()} '{self.x}'"
        return text + (f", and keep only the first {self.limit} characters of the result." if self.limit is not None else ".")

    def complexity(self) -> int:
        return len(self.tasks) + (self.limit is not None) + len(self.x) // 4


def add_constraint(spec: Spec, rng: random.Random) -> Spec:
    return Spec(spec.tasks, spec.x, limit=rng.randint(1, max(1, len(spec.x) - 1)))


def deepen(spec: Spec, rng: random.Random) -> Spec:
    """Chain one more task after the existing ones."""
    return Spec(spec.tasks + (rng.choice(sorted(TASKS)),), spec.x, spec.limit)


def lengthen_input(spec: Spec, rng: random.Random) -> Spec:
    """Concretise: use a longer, more specific input."""
    return Spec(spec.tasks, spec.x + "".join(rng.choice(LETTERS) for _ in range(rng.randint(2, 4))), spec.limit)


EVOLUTIONS = {"add_constraint": add_constraint, "deepen": deepen, "lengthen_input": lengthen_input}


def evolve(spec: Spec, rounds: int, rng: random.Random) -> list[Spec]:
    """The chain of specs produced by applying `rounds` randomly chosen operators one after the other."""
    chain = [spec]
    for _ in range(rounds):
        chain.append(EVOLUTIONS[rng.choice(sorted(EVOLUTIONS))](chain[-1], rng))
    return chain


# ------------------------------------------------------------------ instruction back-translation

def backtranslate(x: str, output: str, rng: random.Random, n_candidates: int = 3, sharpness: float = 10.0,
                  noise: float = 0.0) -> tuple[str, float, str]:
    """Given an input and a response (no instruction), propose `n_candidates` instructions at random and score each
    by a fake likelihood of the response given it: `sharpness` when that task really maps x to the response, 1
    otherwise, times a log-normal noise factor (the score of a real model is not an oracle).
    Returns (best candidate, its score, the first candidate). Ties go to the earliest candidate."""
    cands = [rng.choice(sorted(TASKS)) for _ in range(n_candidates)]
    scores = [(sharpness if TASKS[c](x) == output else 1.0) * math.exp(rng.gauss(0.0, noise)) for c in cands]
    i = max(range(len(cands)), key=lambda j: (scores[j], -j))
    return cands[i], scores[i], cands[0]


# ------------------------------------------------------------------ verification

class FakeJudge:
    """An AI judge as a noisy scorer in [0, 1]: correct answers average 0.75 and wrong ones 0.4, with Gaussian noise."""

    def __init__(self, noise: float = 0.2, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.noise = noise

    def score(self, correct: bool) -> float:
        return min(1.0, max(0.0, self.rng.gauss(0.75 if correct else 0.4, self.noise)))


def agreement_with_execution(truth: list[bool], judge: FakeJudge, threshold: float = 0.55) -> dict[str, float]:
    """Compare keeping an example by the judge's score against keeping it by execution (the ground truth here)."""
    kept = [judge.score(t) >= threshold for t in truth]
    tp = sum(k and t for k, t in zip(kept, truth))
    return {"kept": sum(kept) / len(kept), "precision": tp / max(sum(kept), 1), "recall": tp / max(sum(truth), 1),
            "kappa": cohen_kappa([int(k) for k in kept], [int(t) for t in truth])}

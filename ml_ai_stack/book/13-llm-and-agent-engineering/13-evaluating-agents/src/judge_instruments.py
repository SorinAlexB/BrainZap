"""Judges as versioned instruments (chapter 13.13): two stand-in judges that score the same answers on different scales, a score
record that carries the judge's identity, a comparison that refuses to mix identities, a spot-check cost and interval, and
weaker and stronger judges measured against ground truth. All judges are deterministic stand-ins."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from llm_evals import extract_final_number, fake_pointwise_judge


@dataclass(frozen=True)
class JudgeVersion:
    model: str
    prompt: str
    scale: str                       # "pass/fail" or "1-5"

    def __str__(self) -> str:
        return f"{self.model}|{self.prompt}|{self.scale}"


@dataclass(frozen=True)
class ScoreRecord:
    value: float
    judge: JudgeVersion


class JudgeMismatch(ValueError):
    pass


class PassFailJudge:
    """Strict prompt, pass/fail: usually right, a little swayed by fluent wrong answers."""
    version = JudgeVersion("judge-small", "strict-v1", "pass/fail")

    def score(self, question: str, answer: str, reference: str) -> ScoreRecord:
        return ScoreRecord(float(fake_pointwise_judge(question, answer, reference, error_rate=0.08, leniency=0.25)), self.version)


class FriendlyRatingJudge:
    """Friendly prompt, 1 to 5 stars: a correct full sentence gets 5, a correct bare number 4, a wrong full sentence 2 and a
    wrong bare number 1, with a 10 percent chance of drifting one star (deterministic per item)."""
    version = JudgeVersion("judge-small", "friendly-v2", "1-5")

    def score(self, question: str, answer: str, reference: str) -> ScoreRecord:
        correct = extract_final_number(answer) == reference
        fluent = len(answer.split()) > 1
        stars = (5 if fluent else 4) if correct else (2 if fluent else 1)
        rng = random.Random(f"friendly|{question}|{answer}")
        if rng.random() < 0.10:
            stars = min(5, max(1, stars + rng.choice([-1, 1])))
        return ScoreRecord(float(stars), self.version)


def mean_score(records: list[ScoreRecord]) -> ScoreRecord:
    """Average scores. Refuses to average records made by different judges: the numbers are not on one scale."""
    versions = {r.judge for r in records}
    if len(versions) != 1:
        raise JudgeMismatch(f"cannot average scores from {len(versions)} different judges: {sorted(map(str, versions))}")
    return ScoreRecord(float(np.mean([r.value for r in records])), next(iter(versions)))


def compare(a: ScoreRecord, b: ScoreRecord) -> float:
    """b minus a, only if both scores come from the same judge version."""
    if a.judge != b.judge:
        raise JudgeMismatch(f"{a.judge} versus {b.judge}")
    return b.value - a.value


# ---------------------------------------------------------------- spot checks

def spot_check_plan(requests: int, rate: float, cost_per_judgement: float, expected_pass: float = 0.8, z: float = 1.959964) -> dict[str, float]:
    """Judge a random `rate` of traffic: how many judgements, what they cost, and the 95 percent half-width of the
    pass-rate estimate, z * sqrt(p (1 - p) / n)."""
    n = int(requests * rate)
    return {"judged": n, "cost": n * cost_per_judgement, "half_width": z * math.sqrt(expected_pass * (1 - expected_pass) / n)}


# ---------------------------------------------------------------- judge strength

def judge_vs_truth(error_rate: float, leniency: float, questions_answers: list[tuple[str, str, str]], truth: list[int]) -> dict[str, float]:
    """Agreement and Cohen's kappa of a pass/fail judge with the true correctness of each answer."""
    verdicts = [fake_pointwise_judge(q, a, r, error_rate=error_rate, leniency=leniency) for q, a, r in questions_answers]
    verdicts, truth_a = np.array(verdicts), np.array(truth)
    po = float(np.mean(verdicts == truth_a))
    pe = float(np.mean(verdicts) * np.mean(truth_a) + (1 - np.mean(verdicts)) * (1 - np.mean(truth_a)))
    return {"pass_rate": float(verdicts.mean()), "agreement": po, "kappa": (po - pe) / (1 - pe)}

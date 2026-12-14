"""Evaluation tools for LLM applications: metrics, graders, judges with bias
checks, bootstrap confidence intervals and a regression gate.

The "models" and the "judge" here are deterministic stand-ins, NOT real
LLMs. Their mistakes and biases are planted on purpose, so that every
evaluation technique has something real to detect.
"""
from __future__ import annotations

import math
import random
import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

# ------------------------------------------------------------- metrics

_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization: lowercase, drop punctuation and the articles
    a/an/the, collapse whitespace."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, references: Sequence[str]) -> float:
    """1.0 if the normalized prediction equals any normalized reference."""
    p = normalize_answer(prediction)
    return float(any(p == normalize_answer(r) for r in references))


def token_f1(prediction: str, references: Sequence[str]) -> float:
    """Token-level F1 on normalized text, best over references.
    precision = overlap / |pred tokens|, recall = overlap / |ref tokens|,
    overlap counts shared tokens with multiplicity."""
    best = 0.0
    p_toks = normalize_answer(prediction).split()
    for ref in references:
        r_toks = normalize_answer(ref).split()
        if not p_toks or not r_toks:
            best = max(best, float(p_toks == r_toks))
            continue
        overlap = sum((Counter(p_toks) & Counter(r_toks)).values())
        if overlap == 0:
            continue
        precision, recall = overlap / len(p_toks), overlap / len(r_toks)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def extract_final_number(text: str) -> str | None:
    """Pull the last number out of a free-text answer ('The answer is 57.')."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


# --------------------------------------------------------- golden set

@dataclass(frozen=True)
class Example:
    id: str
    question: str
    references: tuple[str, ...]
    tags: tuple[str, ...] = ()


def make_golden_set(n: int = 200, seed: int = 0) -> list[Example]:
    """Two-digit addition questions, tagged 'carry' when the units overflow."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        tags = ("carry",) if a % 10 + b % 10 >= 10 else ("no-carry",)
        out.append(Example(f"q{i:03d}", f"What is {a} + {b}?", (str(a + b),), tags))
    return out


def _operands(question: str) -> tuple[int, int]:
    a, b = map(int, re.findall(r"\d+", question))
    return a, b


def fake_model(version: str) -> Callable[[str], str]:
    """Stand-in models with planted weaknesses on carries.

    v1: verbose ('The answer is 57.'), forgets the carry 30% of the time.
    v2: terse ('57'), forgets the carry 15% of the time, but now also slips
        on 3% of no-carry questions (a regression).
    Each (version, question) pair is decided by its own seeded RNG, so results
    are identical on every run.
    """
    def answer(question: str) -> str:
        a, b = _operands(question)
        rng = random.Random(f"{version}|{question}")
        carry = a % 10 + b % 10 >= 10
        value = a + b
        if version == "v1":
            if carry and rng.random() < 0.30:
                value -= 10
            return f"The answer is {value}."
        if version == "v2":
            if (carry and rng.random() < 0.15) or (not carry and rng.random() < 0.03):
                value -= 10 if carry else 1
            return str(value)
        raise ValueError(version)
    return answer


def run_eval(model: Callable[[str], str], golden: list[Example],
             metric: Callable[[str, Sequence[str]], float]) -> np.ndarray:
    """Score every example; returns a per-example score array."""
    return np.array([metric(model(ex.question), ex.references) for ex in golden], dtype=float)


# ------------------------------------------------------------- rubric

@dataclass(frozen=True)
class Criterion:
    name: str
    weight: float
    check: Callable[[str, Example], bool]


def rubric_score(answer: str, example: Example, rubric: list[Criterion]) -> tuple[float, dict]:
    """Weighted fraction of rubric criteria met, plus the per-criterion verdicts."""
    verdicts = {c.name: bool(c.check(answer, example)) for c in rubric}
    total = sum(c.weight for c in rubric)
    return sum(c.weight for c in rubric if verdicts[c.name]) / total, verdicts


# -------------------------------------------------------- LLM-as-judge

def fake_pairwise_judge(question: str, first: str, second: str, reference: str,
                        position_bias: float = 0.3, verbosity_bias: float = 0.4,
                        noise: float = 0.3) -> str:
    """Stand-in judge: returns 'first' or 'second'.

    It perceives correctness (+1 for a correct answer), but adds a bonus to
    whichever answer is shown first and a bonus that grows with the log of
    the length ratio, plus deterministic noise. These are the biases reported
    for real LLM judges (Zheng et al. 2023)."""
    rng = random.Random(f"judge|{question}|{first}|{second}")

    def quality(ans: str) -> float:
        return float(extract_final_number(ans) == reference)

    score_1 = quality(first) + position_bias + rng.gauss(0, noise)
    score_2 = quality(second) + rng.gauss(0, noise)
    score_1 += verbosity_bias * math.log(len(first) / len(second))
    return "first" if score_1 >= score_2 else "second"


def fake_pointwise_judge(question: str, answer: str, reference: str,
                         error_rate: float = 0.08, leniency: float = 0.25) -> int:
    """Stand-in pass/fail judge. Usually right, but flips a correct verdict
    with probability `error_rate`, and passes a wrong answer that is phrased
    as a full sentence with probability `leniency` (it is swayed by fluent
    wording). Returns 1 (pass) or 0 (fail)."""
    rng = random.Random(f"pointwise|{question}|{answer}")
    correct = extract_final_number(answer) == reference
    if not correct and len(answer.split()) > 1 and rng.random() < leniency:
        return 1
    if rng.random() < error_rate:
        return int(not correct)
    return int(correct)


def swap_consistency(judge: Callable[..., str], items: list[tuple[str, str, str, str]]) -> dict:
    """Run each comparison in both orders.

    Returns the fraction of items where the verdict is consistent (the same
    answer wins in both orders) and, among inconsistent items, how often the
    first slot won both times (pure position bias)."""
    consistent, first_both = 0, 0
    for q, a, b, ref in items:
        v1 = judge(q, a, b, ref)                     # a shown first
        v2 = judge(q, b, a, ref)                     # b shown first
        winner_1 = a if v1 == "first" else b
        winner_2 = b if v2 == "first" else a
        if winner_1 == winner_2:
            consistent += 1
        elif v1 == v2 == "first":
            first_both += 1
    n = len(items)
    return {"consistent": consistent / n, "first_slot_won_both": first_both / n}


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Agreement between two raters beyond chance: (p_o - p_e) / (1 - p_e)."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return 1.0 if p_e == 1 else (p_o - p_e) / (1 - p_e)


# --------------------------------------------------- uncertainty

def bootstrap_ci(scores: np.ndarray, n_boot: int = 10_000, level: float = 0.95,
                 seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI for the mean score: (mean, low, high).

    Resample the eval set with replacement n_boot times, take the mean of each
    resample, and report the middle `level` fraction of those means."""
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, dtype=float)
    idx = rng.integers(0, len(scores), size=(n_boot, len(scores)))
    means = scores[idx].mean(axis=1)
    alpha = (1 - level) / 2
    return float(scores.mean()), float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def paired_bootstrap_diff(new: np.ndarray, old: np.ndarray, n_boot: int = 10_000,
                          level: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """CI for mean(new - old) on the same examples. Resampling *pairs* keeps
    the correlation between the two systems, which makes the CI much narrower
    than comparing two separate CIs."""
    return bootstrap_ci(np.asarray(new, float) - np.asarray(old, float), n_boot, level, seed)


def normal_ci(scores: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean +/- z * standard error (the CLT approximation)."""
    from statistics import NormalDist
    scores = np.asarray(scores, dtype=float)
    z = NormalDist().inv_cdf(0.5 + level / 2)
    se = scores.std(ddof=1) / math.sqrt(len(scores))
    m = float(scores.mean())
    return m, float(m - z * se), float(m + z * se)


# ----------------------------------------------------- regression gate

@dataclass
class GateResult:
    passed: bool
    diff: tuple[float, float, float]
    regressions: list[str]
    reason: str


def regression_gate(new: np.ndarray, old: np.ndarray, ids: list[str],
                    tolerance: float = 0.0, max_regressions: int | None = None,
                    seed: int = 0) -> GateResult:
    """Block a release when the new version is credibly worse.

    Fails if the lower end of the 95% paired-bootstrap CI for (new - old) is
    below -tolerance, or if more than `max_regressions` examples that used to
    pass now fail. Always returns the list of regressed example ids."""
    diff = paired_bootstrap_diff(new, old, seed=seed)
    regressions = [i for i, n, o in zip(ids, new, old) if o >= 1 and n < 1]
    if diff[1] < -tolerance:
        return GateResult(False, diff, regressions,
                          f"possible drop: 95% CI of the change reaches {diff[1]:+.3f}")
    if max_regressions is not None and len(regressions) > max_regressions:
        return GateResult(False, diff, regressions,
                          f"{len(regressions)} examples regressed (limit {max_regressions})")
    return GateResult(True, diff, regressions, "ok")


# ---------------------------------------------------- agent trajectories

def trajectory_metrics(traces: list[dict], tool_names: set[str]) -> dict[str, float]:
    """Summaries from agent traces. Each trace is
    {"success": bool, "steps": [{"tool": name, "valid_args": bool}, ...], "cost": float}.
    Reports task success, mean steps, invalid-tool rate, invalid-argument
    rate and mean cost: the failure modes Huyen (2025, ch. 6) lists."""
    calls = [s for t in traces for s in t["steps"]]
    n_calls = max(1, len(calls))
    return {
        "success_rate": sum(t["success"] for t in traces) / len(traces),
        "mean_steps": sum(len(t["steps"]) for t in traces) / len(traces),
        "invalid_tool_rate": sum(s["tool"] not in tool_names for s in calls) / n_calls,
        "invalid_args_rate": sum(s["tool"] in tool_names and not s["valid_args"] for s in calls) / n_calls,
        "mean_cost": sum(t["cost"] for t in traces) / len(traces),
    }


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased pass^k for ONE task run n times with c successes (Yao et al. 2024, tau-bench).

    pass^k = C(c, k) / C(n, k): the chance that k runs drawn without replacement
    from the n runs all succeeded. The benchmark score averages this over tasks.
    """
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("need 0 <= c <= n and 1 <= k <= n")
    return math.comb(c, k) / math.comb(n, k)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for ONE task: 1 - C(n - c, k) / C(n, k) (Chen et al. 2021, as in chapter 12.19)."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("need 0 <= c <= n and 1 <= k <= n")
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean_over_tasks(estimator: Callable[[int, int, int], float], runs: dict[str, list[bool]], k: int) -> float:
    """Average a per-task estimator (`pass_hat_k` or `pass_at_k`) over tasks, given each task's list of run outcomes."""
    return sum(estimator(len(r), sum(r), k) for r in runs.values()) / len(runs)

"""Solutions to the exercises of chapter 13.16."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from planning import (GENERAL_KNOWLEDGE, FakeAssistant, automation_stage, diagnose_failure, steps_to_reach,  # noqa: E402
                      wilson_interval)


def exercise1_promote() -> dict[str, object]:
    """45/50 = 0.90: by estimate that is run. The Wilson interval is about [0.79, 0.96], so its lower end 0.79 gives walk.
    Keeping the rate at 0.90, the lower bound first reaches 0.80 at about n = 54: the half-width shrinks like 1/sqrt(n)."""
    lo, hi = wilson_interval(45, 50)
    n = next(n for n in range(10, 5000) if wilson_interval(round(0.9 * n), n)[0] >= 0.80)
    return {"by_estimate": automation_stage(0.9), "by_bound": automation_stage(lo), "interval": (lo, hi), "n_for_0.80": n}


def exercise2_rounds() -> tuple[int, int]:
    """e0 = 0.3. To 0.1: ln(0.1/0.3)/ln(0.75) = 3.82, so 4 rounds. To 0.01: ln(0.01/0.3)/ln(0.75) = 11.82, so 12 rounds
    in total, 8 more."""
    to90 = steps_to_reach(0.7, 0.9, 0.25)
    to99 = steps_to_reach(0.7, 0.99, 0.25)
    return to90, to99 - to90


def rounds_table(start: float, targets: list[float], f: float) -> list[tuple[float, int, int]]:
    """(target, total rounds, extra rounds over the previous target)."""
    rows, prev = [], 0
    for t in targets:
        k = steps_to_reach(start, t, f)
        rows.append((t, k, k - prev))
        prev = k
    return rows


def count_failures(outputs: list[str], golds: list[str]) -> Counter:
    return Counter(diagnose_failure(o, g) for o, g in zip(outputs, golds))


def exercise4_base_on_format() -> Counter:
    """The base assistant knows every answer but writes a sentence, so all eight are 'behaviour' failures: fine-tuning (or,
    cheaper, a stricter prompt with examples) is the tool to try, not retrieval."""
    a = FakeAssistant()
    qs = list(GENERAL_KNOWLEDGE)
    return count_failures([a(q) for q in qs], [GENERAL_KNOWLEDGE[q] for q in qs])


def plateau_accuracy(start: float, f0: float, rho: float, terms: int = 2000) -> float:
    """e_k = e0 prod_{j<k} (1 - f0 rho^j). Because sum_j f0 rho^j = f0 / (1 - rho) is finite, the infinite product
    converges to a positive number (a product of factors 1 - a_j with summable a_j < 1 does not go to zero). So
    the programme stalls at accuracy 1 - e0 prod_j (1 - f0 rho^j) however many rounds you add."""
    e = 1.0 - start
    for j in range(terms):
        e *= 1.0 - f0 * rho ** j
    return 1.0 - e


def exercise5_plateau() -> float:
    """For (0.8, 0.3, 0.8) the plateau is about 0.96 (0.9615): the 99 percent target is unreachable at this rate of
    shrinking returns, however long the project runs; the plan must change the approach, for example better data, a
    different model or a narrower scope."""
    return plateau_accuracy(0.8, 0.3, 0.8)



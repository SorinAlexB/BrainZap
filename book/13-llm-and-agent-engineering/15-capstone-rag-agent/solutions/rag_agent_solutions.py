"""Solutions to the exercises of chapter 13.15. Tested by tests/test_rag_agent.py.

Written answers are in the docstrings."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_agent import (CALC_MONTH, CALC_STORAGE, CALC_STUDENT, CALC_YEAR, FakeRagAgentModel,  # noqa: E402
                       abstained, by_kind, run_agent_system, run_one_shot_system)


def tag_failure(item: dict, row: dict) -> str:
    """Exercise 1. Name the likeliest cause of a wrong answer.

    "ok"            the answer is correct.
    "hallucination" an unanswerable question was answered anyway.
    "retrieval"     an answerable question whose gold documents did not all reach the model.
    "false_abstain" the system declined although the documents were there.
    "reading"       the documents were there, the system answered, and the answer is wrong.
    The order matters: retrieval is checked before the reader, because a missing document
    explains any later error."""
    if row["correct"]:
        return "ok"
    if item["kind"] == "unanswerable":
        return "hallucination"
    if row["recall"] is not None and row["recall"] < 1:
        return "retrieval"
    return "false_abstain" if abstained(row["answer"]) else "reading"


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Exercise 2. Wilson score interval for a proportion, 95 percent by default.

    centre = (p + z^2 / 2n) / (1 + z^2 / n)
    half   = z * sqrt(p (1 - p) / n + z^2 / 4n^2) / (1 + z^2 / n)
    Unlike the plain normal interval it stays inside [0, 1] and is not degenerate at p = 1,
    which matters for an accuracy of 34 out of 36."""
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def is_calc_question(question: str) -> bool:
    return any(p.search(question) for p in (CALC_MONTH, CALC_YEAR, CALC_STUDENT, CALC_STORAGE))


def routed_rows(items: list[dict], retriever) -> tuple[list[dict], float]:
    """Exercise 3. Send calculation-shaped questions to the agent and everything else to the
    one-shot pipeline. Returns (rows, share of questions sent to the cheap path).

    The cheap path makes one retrieval and one read, so the agent's extra prompts (each
    re-sends the transcript) are only paid where a tool is needed."""
    rows = [run_agent_system(it, retriever) if is_calc_question(it["q"]) else run_one_shot_system(it, retriever)
            for it in items]
    cheap = sum(not is_calc_question(it["q"]) for it in items) / len(items)
    return rows, cheap


def overlap_tradeoff(items: list[dict], retriever, values=(1, 2, 3)) -> dict[int, dict[str, float]]:
    """Exercise 4. Accuracy by question kind for each `min_overlap` of the stand-in model.

    On this set `min_overlap=1` lets an unanswerable question through (it shares one word with a
    paragraph) without helping the facts overall, and `min_overlap=3` makes the stand-in decline
    facts it used to answer. The kinds move in different directions, so split accuracy by kind."""
    return {v: by_kind([run_agent_system(it, retriever, model_factory=lambda v=v: FakeRagAgentModel(min_overlap=v))
                        for it in items]) for v in values}


def budget_sweep(items: list[dict], retriever, budgets=(1, 2, 3, 4, 5, 6)) -> dict[int, float]:
    """Exercise 5. Overall accuracy as a function of the agent's step limit.

    A calc question needs up to four steps (two searches, calculate, answer) and a rephrased
    search adds one; a fact needs two (search, answer). Below those numbers the loop stops
    with stop_reason max_steps and the answer is None."""
    return {b: float(np.mean([run_agent_system(it, retriever, max_steps=b)["correct"] for it in items]))
            for b in budgets}

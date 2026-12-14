"""Reference solutions for the chapter 13.10 exercises.

Exercise 5 (written). (a) A support bot answering FAQs from one knowledge
base: one agent. The task does not split, the context is small, and every
extra agent adds tokens, latency and a handoff to get wrong. (b) A due-
diligence report on 40 companies, each needing several web searches:
orchestrator-workers. The parts are independent, the combined search results
would not fit one context, and workers can run in parallel; the lead must
give each worker a precise spec and check its output. (c) Grading whether
a proof is correct: not a vote of copies of one model, since they share
blind spots; use one strong grader with a checker (a proof assistant or a
reference solution), or genuinely different graders and look at disagreement.
"""
from __future__ import annotations

import itertools
import math
import re

from multi_agent import majority_accuracy_exact


def agents_needed(p: float, target: float, max_n: int = 10_001) -> int:
    """Exercise 1: smallest odd n whose independent majority reaches target."""
    if p <= 0.5:
        raise ValueError("with p <= 0.5 more voters never help")
    for n in range(1, max_n + 1, 2):
        if majority_accuracy_exact(n, p) >= target:
            return n
    raise ValueError("target not reached")


def step_success_with_retries(p: float, catch: float, retries: int) -> float:
    """Exercise 2: one step with a verifier.

    Each attempt succeeds with probability p. A failed attempt is caught by
    the verifier with probability `catch` and retried (at most `retries`
    times); an uncaught failure slips through and the step fails. So the step
    succeeds on attempt i (0-based) with probability ((1-p)*catch)^i * p.
    """
    q = (1 - p) * catch
    return sum(q ** i * p for i in range(retries + 1))


def chain_with_retries(p: float, catch: float, retries: int, n_steps: int) -> float:
    return step_success_with_retries(p, catch, retries) ** n_steps


def handoff_summary(messages: list[dict]) -> list[dict]:
    """Exercise 3: hand over a short context that keeps what matters.

    Keeps the last user message and appends every order number and e-mail
    address mentioned anywhere in the conversation, so a specialist does not
    lose them when the history is dropped.
    """
    user_texts = [m["content"] for m in messages if m["role"] == "user"]
    joined = " ".join(user_texts)
    orders = sorted(set(re.findall(r"order (\d+)", joined, re.I)))
    emails = sorted(set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", joined)))
    facts = []
    if orders:
        facts.append("order " + ", order ".join(orders))
    if emails:
        facts.append("email " + ", ".join(emails))
    content = user_texts[-1] + (" [facts: " + "; ".join(facts) + "]" if facts else "")
    return [{"role": "user", "content": content}]


def log_odds_weights(accuracies: list[float]) -> list[float]:
    """Exercise 4: optimal weights for independent binary voters,
    w_i = log(p_i / (1 - p_i)) (Nitzan and Paroush, 1982)."""
    return [math.log(p / (1 - p)) for p in accuracies]


def exact_vote_accuracy(accuracies: list[float], weights: list[float]) -> float:
    """P(weighted vote is right) by enumerating every right/wrong pattern.
    A vote is right when the weight of right voters exceeds half the total;
    an exact tie counts as half right (a coin flip)."""
    total = sum(weights)
    acc = 0.0
    for pattern in itertools.product([True, False], repeat=len(accuracies)):
        prob = math.prod(p if r else 1 - p for p, r in zip(accuracies, pattern))
        right = sum(w for w, r in zip(weights, pattern) if r)
        if math.isclose(2 * right, total):
            acc += prob / 2
        elif 2 * right > total:
            acc += prob
    return acc

"""Hand-written fake-model policies and toy tools for the demos of chapter 15.16.

These are deterministic stand-ins for a language model (see FakeLLM in agent_patterns.py), not
language models. Each handler takes the prompt body and returns a reply, the way a real model
would return text. They are small on purpose: the chapter tests the control flow around them.
"""
from __future__ import annotations

import re

from agent_patterns import FakeLLM, noisy_label_handler

STOCK = {"widget": 120.0, "gadget": 45.0}
PRICE = {"widget": 2.5, "gadget": 10.0}


def tool_stock(item: str) -> float:
    if item not in STOCK:
        raise ValueError(f"no such item: {item}")
    return STOCK[item]


def tool_price(item: str) -> float:
    if item not in PRICE:
        raise ValueError(f"no such item: {item}")
    return PRICE[item]


# ---- support tickets (chaining and routing) ------------------------------------------------------

def _extract(body: str) -> str:
    order = re.search(r"\b(\d{4})\b", body)
    issue = "damaged" if "damaged" in body.lower() else "unspecified"
    wants = "refund" if "refund" in body.lower() else "replacement" if "replace" in body.lower() else "unknown"
    return f"order={order.group(1) if order else 'none'}; issue={issue}; wants={wants}"


def _draft(body: str) -> str:
    f = dict(p.split("=") for p in body.split("; "))
    return f"Sorry about the {f['issue']} item in order {f['order']}. We have started a {f['wants']}."


def _classify(body: str) -> str:
    low = body.lower()
    if any(w in low for w in ("invoice", "charged", "refund", "bill")):
        return "billing"
    if any(w in low for w in ("error", "crash", "login", "bug")):
        return "technical"
    return "other"


# ---- fake handlers for the other patterns ---------------------------------------------------------

def _plan_subtasks(body: str) -> str:
    files = re.findall(r"[\w]+\.py", body)
    return "\n".join(f"summarize {f}" for f in files)


def _work(body: str) -> str:
    name = body.split()[-1]
    return f"{name}: {len(name)} characters in its name, 1 summary line"


def _generate(body: str) -> str:
    fb = body.rsplit("feedback:", 1)[-1].strip()
    if not fb:
        return "How to request a refund for your damaged order quickly and easily"
    if "too long" in fb:
        return "Request a refund for a damaged order!"
    return "Request a refund for a damaged order"


def title_evaluator(draft: str) -> tuple[bool, str]:
    """Programmatic evaluator: contains 'refund', at most 40 characters, no exclamation mark."""
    problems = []
    if "refund" not in draft.lower():
        problems.append("missing keyword refund")
    if len(draft) > 40:
        problems.append(f"too long: {len(draft)} characters, limit 40")
    if "!" in draft:
        problems.append("remove the exclamation mark")
    return (not problems, "; ".join(problems))


def _react(body: str) -> str:
    question = body.split("\n", 1)[0]
    item = question.split()[-1]
    obs = re.findall(r"^Observation: (.*)$", body, re.M)
    if obs and obs[-1].startswith("error"):
        return f"Thought: the lookup failed.\nFinal Answer: I cannot answer, {obs[-1]}"
    if len(obs) == 0:
        return f"Thought: I need the stock of {item}.\nAction: stock[{item}]"
    if len(obs) == 1:
        return f"Thought: now the price of {item}.\nAction: price[{item}]"
    value = float(obs[0]) * float(obs[1])
    return f"Thought: multiply stock by price.\nFinal Answer: {value:g}"


BUGGY = "def second_largest(xs):\n    return sorted(xs)[-2]\n"
FIXED = ("def second_largest(xs):\n    s = sorted(set(xs))\n    return s[-2] if len(s) > 1 else None\n")


def _attempt(body: str) -> str:
    return FIXED if "distinct" in body else BUGGY


def _reflect(body: str) -> str:
    return "The failing tests contain repeated values; work on distinct values, and handle fewer than two."


def _plan(body: str) -> str:
    goal, _, note = body.partition("\n")
    items = re.split(r",| and ", goal.split(" of ", 1)[1])
    items = [i.strip() for i in items if i.strip()]
    bad = re.findall(r"no such item: (\w+)", note)
    items = [i for i in items if i not in bad]
    lines = []
    for i in items:
        lines += [f"{i}_s = stock({i})", f"{i}_p = price({i})"]
    lines.append("answer = " + " + ".join(f"{i}_s * {i}_p" for i in items))
    return "\n".join(lines)


def _debater(body: str) -> str:
    head, _, rest = body.partition("\n")
    agent = int(re.search(r"agent=(\d+)", head).group(1))
    rnd = int(re.search(r"round=(\d+)", head).group(1))
    lines = rest.split("\n")[1:]                     # drop the question line
    own = [ln[5:] for ln in lines if ln.startswith("own: ")]
    others = [ln for ln in lines if ln.strip() and not ln.startswith("own: ")]
    if rnd == 0 or not own:
        return "42" if agent < 2 else "41"
    seen = others + own * 1
    top = max(seen.count(a) for a in set(seen))
    return own[0] if seen.count(own[0]) == top else min(a for a in set(seen) if seen.count(a) == top)


def _judge(body: str) -> str:
    answers = [ln for ln in body.split("\n") if ln.strip()]
    return max(sorted(set(answers)), key=answers.count)


def make_fake_llm(p_vote: float = 0.7) -> FakeLLM:
    """One fake model with a handler per task used in the chapter."""
    truth = {f"q{i}": "yes" if i % 2 else "no" for i in range(400)}
    return FakeLLM({
        "extract": _extract, "draft": _draft, "polish": lambda b: b + " Best regards, Support.",
        "classify": _classify,
        "answer-billing": lambda b: "Billing: we will review the charge within 2 days.",
        "answer-technical": lambda b: "Technical: please send the error log.",
        "answer-other": lambda b: "Other: forwarded to a human agent.",
        "vote": noisy_label_handler(truth, p_vote),
        "plan-subtasks": _plan_subtasks, "work": _work,
        "synthesize": lambda b: " | ".join(b.split("\n")),
        "generate": _generate, "react": _react, "attempt": _attempt, "reflect": _reflect,
        "plan": _plan, "debater": _debater, "judge": _judge,
    })


VOTE_TRUTH = {f"q{i}": "yes" if i % 2 else "no" for i in range(400)}

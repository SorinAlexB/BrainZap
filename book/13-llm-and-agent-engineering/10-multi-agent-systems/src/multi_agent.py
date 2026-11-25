"""Multi-agent patterns with deterministic stand-in "LLMs".

Nothing here calls a real model. Each agent is a small rule-based function so
that the control flow (orchestration, debate, handoffs) and its failure modes
can be run, measured and tested offline. Swap the functions for real model
calls to get a real system; the orchestration code stays the same.
"""
from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


def count_tokens(text: str) -> int:
    """Crude token proxy: words and punctuation marks. Real tokenizers differ,
    but the relative costs between designs are what we compare."""
    return len(re.findall(r"\w+|[^\w\s]", text))


# ------------------------------------------------------ orchestrator-workers

# A tiny fictional knowledge base, split across "documents" so that each
# worker reads only its own source. Fictional on purpose: no real-world facts.
DOCUMENTS = {
    "Avalon": "Avalon is a river port. Its population is 1.20 million. It exports glass.",
    "Brightwater": "Brightwater sits on a lake. Population: 0.85 million. Known for textiles.",
    "Cobalt Bay": "Cobalt Bay is a mining town of 0.31 million people.",
    "Dunmore": "Dunmore is famous for its bridges.",            # no population given
}


@dataclass
class Usage:
    """Token and call accounting for one run."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    max_call_tokens: int = 0      # the largest context any single call needed

    def add(self, prompt: str, reply: str) -> None:
        n_in, n_out = count_tokens(prompt), count_tokens(reply)
        self.calls += 1
        self.input_tokens += n_in
        self.output_tokens += n_out
        self.max_call_tokens = max(self.max_call_tokens, n_in + n_out)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


def fake_planner(task: str) -> list[str]:
    """Stand-in for an orchestrator LLM: split 'Compare the population of A, B
    and C' into one sub-question per city."""
    m = re.search(r"population of (.+?)[.?]?$", task)
    if not m:
        return [task]
    names = re.split(r",\s*|\s+and\s+", m.group(1))
    return [f"What is the population of {n.strip()}?" for n in names if n.strip()]


def fake_worker(question: str, document: str) -> str:
    """Stand-in for a worker LLM reading one document. Answers 'X: N million'
    or 'X: unknown' when the document does not say."""
    city = re.search(r"population of (.+?)\?", question).group(1)
    m = re.search(r"(\d+\.\d+) million", document)
    return f"{city}: {m.group(1)} million" if m else f"{city}: unknown"


def verify_worker_answer(answer: str) -> bool:
    """Orchestrator-side check: a usable answer contains a number."""
    return re.search(r"\d", answer) is not None


def synthesize(answers: list[str]) -> str:
    """Stand-in for the orchestrator's final LLM call: rank cities with a
    number, list the unknown ones, and (like a real LLM would) repeat any
    other claim a worker made without checking it."""
    known, unknown, other = [], [], []
    for a in answers:
        city, value = a.split(": ", 1)
        m = re.fullmatch(r"(\d+(?:\.\d+)?) million", value)
        if m:
            known.append((float(m.group(1)), city))
        elif value == "unknown":
            unknown.append(city)
        else:
            other.append(f"{city} ({value})")
    known.sort(reverse=True)
    text = "Largest to smallest: " + ", ".join(f"{c} ({v:.2f}M)" for v, c in known) + "."
    if other:
        text += " Also reported: " + ", ".join(other) + "."
    if unknown:
        text += " No population found for: " + ", ".join(unknown) + "."
    return text


def orchestrate(task: str, documents: dict[str, str], parallel: bool = True,
                verify: bool = True) -> tuple[str, Usage, list[str]]:
    """Orchestrator-workers: plan, fan out to workers, check, synthesize.

    Returns (final answer, usage, worker answers). Each worker gets only its
    sub-question and its document: that is the context isolation that makes
    the pattern scale, and also why the orchestrator must write precise
    sub-tasks.
    """
    usage = Usage()
    subtasks = fake_planner(task)
    usage.add(task, "\n".join(subtasks))

    def run(q: str) -> tuple[str, str, str]:
        city = re.search(r"population of (.+?)\?", q).group(1)
        doc = documents.get(city, "")
        prompt = q + "\n" + doc
        return prompt, fake_worker(q, doc), city

    if parallel:
        with ThreadPoolExecutor(max_workers=max(1, len(subtasks))) as pool:
            results = list(pool.map(run, subtasks))       # map keeps input order
    else:
        results = [run(q) for q in subtasks]
    answers = []
    for prompt, ans, city in results:
        usage.add(prompt, ans)
        if verify and not verify_worker_answer(ans):
            ans = f"{city}: unknown"                      # flag it, do not invent
        answers.append(ans)
    final = synthesize(answers)
    usage.add("\n".join(answers), final)
    return final, usage, answers


def single_agent(task: str, documents: dict[str, str]) -> tuple[str, Usage]:
    """Baseline: one call that sees every document at once."""
    usage = Usage()
    subtasks = fake_planner(task)
    context = "\n".join(documents.values())
    answers = []
    for q in subtasks:
        city = re.search(r"population of (.+?)\?", q).group(1)
        answers.append(fake_worker(q, documents.get(city, "")))
    final = synthesize(answers)
    usage.add(task + "\n" + context, final)
    return final, usage


# ------------------------------------------------------------- reliability

def chain_success(p_step: float, n_steps: int) -> float:
    """Probability that n independent steps all succeed: p^n."""
    return p_step ** n_steps


def majority_accuracy_exact(n_agents: int, p: float) -> float:
    """P(strict majority of n independent voters is right), each right w.p. p.
    The Condorcet jury theorem formula: sum over k > n/2 of C(n,k) p^k (1-p)^(n-k)."""
    return sum(math.comb(n_agents, k) * p ** k * (1 - p) ** (n_agents - k)
               for k in range(n_agents // 2 + 1, n_agents + 1))


def simulate_votes(n_agents: int, p: float, rho: float, n_questions: int,
                   seed: int = 0) -> np.ndarray:
    """Simulate who is right on each question. Returns a bool array of shape
    (n_questions, n_agents).

    Each agent is right with probability p (marginally). With probability rho
    an agent copies a shared per-question draw instead of its own, so rho = 0
    gives independent agents and rho = 1 gives n copies of one agent.
    """
    rng = np.random.default_rng(seed)
    shared = rng.random(n_questions) < p                    # one draw per question
    own = rng.random((n_questions, n_agents)) < p
    copy = rng.random((n_questions, n_agents)) < rho
    return np.where(copy, shared[:, None], own)


def majority_accuracy_sim(correct: np.ndarray) -> float:
    n = correct.shape[1]
    return float((correct.sum(axis=1) > n / 2).mean())


def debate(correct: np.ndarray, rounds: int, conform: float,
           seed: int = 0) -> tuple[list[float], np.ndarray]:
    """Simulate debate dynamics on right/wrong answers (binary case).

    Each round, every agent looks at the previous round's answers. With
    probability `conform` it adopts the majority view (keeping its own on a
    tie); otherwise it keeps its answer. Returns (history, final state):
    history is the fraction of agents that are right after each round,
    starting with round 0.

    This models only the social dynamics of debate. Real debate can also add
    new arguments that change minds for good reasons, which a simulation of
    votes cannot capture.
    """
    rng = np.random.default_rng(seed)
    state = correct.copy()
    n = state.shape[1]
    history = [float(state.mean())]
    for _ in range(rounds):
        votes = state.sum(axis=1, keepdims=True)
        majority_right = votes > n / 2
        tie = votes * 2 == n
        target = np.where(tie, state, majority_right)
        switch = rng.random(state.shape) < conform
        state = np.where(switch, target, state)
        history.append(float(state.mean()))
    return history, state


# ---------------------------------------------------------------- handoffs

@dataclass
class Agent:
    """An agent that either answers or hands the conversation to another agent.

    `route` is the stand-in LLM: given the conversation, it returns either
    ("answer", text) or ("handoff", agent_name).
    """
    name: str
    route: Callable[[list[dict]], tuple[str, str]]
    handoffs: list[str] = field(default_factory=list)


class HandoffLoopError(RuntimeError):
    pass


def run_handoffs(agents: dict[str, Agent], start: str, user_message: str,
                 max_handoffs: int = 4) -> tuple[str, list[str], list[dict]]:
    """Run a conversation through handoffs until some agent answers.

    The whole message history moves with the conversation, so a specialist
    sees what the user said to triage. Returns (answer, agents visited,
    messages). Raises HandoffLoopError after `max_handoffs` handoffs and
    ValueError if an agent hands off to an agent it is not allowed to.
    """
    messages = [{"role": "user", "content": user_message}]
    current, visited = start, [start]
    while True:
        kind, value = agents[current].route(messages)
        if kind == "answer":
            messages.append({"role": "assistant", "name": current, "content": value})
            return value, visited, messages
        if len(visited) - 1 >= max_handoffs:
            raise HandoffLoopError(
                f"no answer after {max_handoffs} handoffs: {' -> '.join(visited)} (next: {value})")
        if value not in agents[current].handoffs:
            raise ValueError(f"{current} may not hand off to {value}")
        messages.append({"role": "assistant", "name": current,
                         "content": f"[handoff to {value}]"})
        current = value
        visited.append(current)


def _user_text(messages: list[dict]) -> str:
    return " ".join(m["content"] for m in messages if m["role"] == "user").lower()


def triage_route(messages):
    text = _user_text(messages)
    if re.search(r"refund|invoice|charge", text):
        return "handoff", "billing"
    if re.search(r"error|crash|bug", text):
        return "handoff", "tech"
    return "answer", "Could you tell me whether this is about billing or a technical problem?"


def billing_route(messages):
    text = _user_text(messages)
    order = re.search(r"order (\d+)", text)
    if order:
        return "answer", f"Refund started for order {order.group(1)}."
    return "answer", "Please give me your order number."


def tech_route(messages):
    return "answer", "Please send the error message and your app version."


def make_support_agents() -> dict[str, Agent]:
    return {
        "triage": Agent("triage", triage_route, handoffs=["billing", "tech"]),
        "billing": Agent("billing", billing_route),
        "tech": Agent("tech", tech_route),
    }


def make_pingpong_agents() -> dict[str, Agent]:
    """A misconfigured pair: each thinks a mixed request belongs to the other."""
    def billing(messages):
        if "crash" in _user_text(messages):
            return "handoff", "tech"
        return "answer", "Billing answer."

    def tech(messages):
        if "refund" in _user_text(messages):
            return "handoff", "billing"
        return "answer", "Tech answer."
    return {"billing": Agent("billing", billing, ["tech"]),
            "tech": Agent("tech", tech, ["billing"])}

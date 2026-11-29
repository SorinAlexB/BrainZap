"""Agent design patterns for chapter 15.16, runnable against a fake LLM.

`FakeLLM` is a deterministic STAND-IN for a language model, in the convention of chapter 13:
a hand-written policy, not a model. It is stateless (every call re-reads the prompt it is given),
records every call, and attaches an invented latency to each reply so that sequential and parallel
control flow can be compared. Prompts start with a tag line `[task: name]`; the rest is the body.
Every pattern takes `llm: Callable[[str], str]`, so a real client can be swapped in.
"""
from __future__ import annotations

import ast
import hashlib
import math
import operator
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

LLM = Callable[[str], str]


def tokens(text: str) -> int:
    """About 4 characters per token for English (rule of thumb, chapter 13.14)."""
    return math.ceil(len(text) / 4)


def make_prompt(task: str, body: str = "") -> str:
    return f"[task: {task}]\n{body}"


def split_prompt(prompt: str) -> tuple[str, str]:
    """Return (task, body) of a prompt built by make_prompt."""
    first, _, body = prompt.partition("\n")
    m = re.fullmatch(r"\[task: ([\w\-]+)\]", first)
    if not m:
        raise ValueError(f"prompt has no task tag: {first!r}")
    return m.group(1), body


@dataclass
class Call:
    task: str
    prompt: str
    reply: str
    latency_ms: float


class FakeLLM:
    """Dispatch on the task tag to a hand-written handler. Thread-safe call log.

    latency_ms = base_ms + ms_per_token * tokens(reply): invented numbers for the demos, not measurements.
    """

    def __init__(self, handlers: dict[str, Callable[[str], str]], base_ms: float = 300.0,
                 ms_per_token: float = 20.0):
        self.handlers = handlers
        self.base_ms = base_ms
        self.ms_per_token = ms_per_token
        self.calls: list[Call] = []
        self._lock = threading.Lock()

    def __call__(self, prompt: str) -> str:
        task, body = split_prompt(prompt)
        if task not in self.handlers:
            raise KeyError(f"no handler for task {task!r}")
        reply = self.handlers[task](body)
        call = Call(task, prompt, reply, self.base_ms + self.ms_per_token * tokens(reply))
        with self._lock:
            self.calls.append(call)
        return reply

    def counts(self) -> dict[str, int]:
        return dict(Counter(c.task for c in self.calls))

    def total_latency_ms(self) -> float:
        """Latency if every recorded call ran one after another."""
        return sum(c.latency_ms for c in self.calls)

    def reset(self) -> None:
        self.calls.clear()


def makespan_ms(latencies: list[float], workers: int) -> float:
    """Finish time when jobs are handed, in order, to the least-loaded of `workers` workers."""
    if not latencies:
        return 0.0
    load = [0.0] * max(1, min(workers, len(latencies)))
    for x in latencies:
        i = load.index(min(load))
        load[i] += x
    return max(load)


# --------------------------------------------------------------------------- 1. prompt chaining

@dataclass
class ChainResult:
    outputs: list[str]
    stopped_at: str | None = None     # name of the step whose gate failed, if any

    @property
    def ok(self) -> bool:
        return self.stopped_at is None


def run_chain(llm: LLM, steps: list[tuple[str, Callable[[str], bool] | None]], text: str) -> ChainResult:
    """Feed `text` to the first step, its reply to the next, and so on.

    `steps` is a list of (task, gate). After each step the gate (a plain function, not a model)
    checks the reply; if it returns False the chain stops there instead of passing bad output on.
    """
    outputs: list[str] = []
    for task, gate in steps:
        text = llm(make_prompt(task, text))
        outputs.append(text)
        if gate is not None and not gate(text):
            return ChainResult(outputs, stopped_at=task)
    return ChainResult(outputs)


# --------------------------------------------------------------------------- 2. routing

def route(llm: LLM, text: str, handlers: dict[str, LLM | Callable[[str], str]],
          default: str = "other") -> tuple[str, str]:
    """Classify `text` with one call, then hand it to the matching handler.

    An unknown label falls back to `default`; a label is trusted only if it is a key of `handlers`.
    Returns (label used, handler output).
    """
    label = llm(make_prompt("classify", text)).strip().lower()
    if label not in handlers:
        label = default
    return label, handlers[label](text)


# --------------------------------------------------------------------------- 3. parallelization

def run_sectioning(llm: LLM, prompts: list[str], workers: int = 4) -> list[str]:
    """Independent subtasks, known in advance, run concurrently; results keep input order."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(llm, prompts))


def vote(llm: LLM, task: str, body: str, n: int) -> tuple[str, Counter]:
    """Ask the same question n times (the prompt carries `sample=k` so that a real model would be
    sampled with temperature > 0), return the majority answer and the tally. Ties go to the
    answer that reached its count first."""
    tally: Counter = Counter()
    for k in range(n):
        tally[llm(make_prompt(task, f"sample={k}\n{body}")).strip()] += 1
    best = max(tally.values())
    for answer in tally:                      # insertion order: earliest first
        if tally[answer] == best:
            return answer, tally
    raise AssertionError("unreachable")


def majority_accuracy(n: int, p: float) -> float:
    """P(majority of n independent voters, each right with probability p, is right); n odd."""
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


def noisy_label_handler(truth: dict[str, str], p: float, wrong: str = "wrong") -> Callable[[str], str]:
    """Handler for a fake classifier that is right with probability p, independently per
    (question, sample), decided by a hash so the run is reproducible."""
    def handler(body: str) -> str:
        sample_line, _, question = body.partition("\n")
        h = hashlib.sha256(f"{sample_line}|{question}".encode()).digest()
        u = int.from_bytes(h[:8], "big") / 2**64
        return truth[question] if u < p else wrong
    return handler


# --------------------------------------------------------------------------- 4. orchestrator-workers

def orchestrate(llm: LLM, task: str, workers: int = 4) -> tuple[str, list[str]]:
    """One call decides the subtasks (their number depends on the input), workers run them,
    one call synthesises. Returns (answer, subtasks)."""
    subtasks = [s for s in llm(make_prompt("plan-subtasks", task)).split("\n") if s.strip()]
    results = run_sectioning(llm, [make_prompt("work", s) for s in subtasks], workers)
    answer = llm(make_prompt("synthesize", "\n".join(results)))
    return answer, subtasks


# --------------------------------------------------------------------------- 5. evaluator-optimizer

@dataclass
class OptimizeResult:
    best: str
    history: list[tuple[str, bool, str]]    # (draft, passed, feedback)
    passed: bool

    @property
    def rounds(self) -> int:
        return len(self.history)


def evaluator_optimizer(llm: LLM, brief: str, evaluate: Callable[[str], tuple[bool, str]],
                        max_rounds: int = 4) -> OptimizeResult:
    """Generate, evaluate, feed the feedback back, until the evaluator passes or the budget ends.

    `evaluate(draft) -> (passed, feedback)`. A programmatic check is the best evaluator when the
    criterion can be written down; an LLM judge fits when it cannot. The loop always ends:
    it stops at max_rounds and returns the last draft with passed=False.
    """
    history: list[tuple[str, bool, str]] = []
    feedback = ""
    draft = ""
    for _ in range(max_rounds):
        draft = llm(make_prompt("generate", f"{brief}\nfeedback: {feedback}"))
        ok, feedback = evaluate(draft)
        history.append((draft, ok, feedback))
        if ok:
            return OptimizeResult(draft, history, True)
    return OptimizeResult(draft, history, False)


# --------------------------------------------------------------------------- 6. ReAct

@dataclass
class ReactResult:
    answer: str | None
    trace: list[str]
    steps: int
    stopped: str            # "final" | "step_limit"


_ACTION = re.compile(r"Action:\s*([\w\-]+)\[(.*)\]\s*$", re.M)
_FINAL = re.compile(r"Final Answer:\s*(.*)", re.S)


def run_react(llm: LLM, question: str, tools: dict[str, Callable[[str], str]],
              max_steps: int = 6) -> ReactResult:
    """Thought / Action / Observation until a Final Answer or the step limit.

    The transcript is rebuilt and sent whole on every call, because the model is stateless.
    A tool error is returned as an Observation so the model can react to it.
    """
    transcript = f"Question: {question}"
    trace: list[str] = []
    for step in range(1, max_steps + 1):
        reply = llm(make_prompt("react", transcript)).strip()
        trace.append(reply)
        fin = _FINAL.search(reply)
        if fin:
            return ReactResult(fin.group(1).strip(), trace, step, "final")
        act = _ACTION.search(reply)
        if not act:
            obs = "error: reply had neither an Action nor a Final Answer"
        elif act.group(1) not in tools:
            obs = f"error: unknown tool {act.group(1)!r}; available: {sorted(tools)}"
        else:
            try:
                obs = tools[act.group(1)](act.group(2))
            except Exception as exc:        # tool failures are data for the model
                obs = f"error: {exc}"
        trace.append(f"Observation: {obs}")
        transcript += f"\n{reply}\nObservation: {obs}"
    return ReactResult(None, trace, max_steps, "step_limit")


# --------------------------------------------------------------------------- 7. reflection

@dataclass
class ReflexionResult:
    code: str
    passed: bool
    trials: int
    reflections: list[str]


def run_tests(code: str, fn_name: str, cases: list[tuple[Any, Any]]) -> list[str]:
    """Execute `code` and return a failure message per failing case (empty list = all pass).

    SECURITY: exec runs arbitrary code. Here the code comes from our own fake model. Never exec
    real model output outside a sandbox (container, no network, resource limits).
    """
    ns: dict[str, Any] = {}
    exec(code, {"__builtins__": {"sorted": sorted, "set": set, "len": len, "max": max, "min": min, "range": range, "sum": sum}}, ns)
    failures = []
    for arg, want in cases:
        try:
            got = ns[fn_name](arg)
        except Exception as exc:
            got = f"{type(exc).__name__}"
        if got != want:
            failures.append(f"{fn_name}({arg!r}) returned {got!r}, expected {want!r}")
    return failures


def run_reflexion(llm: LLM, spec: str, fn_name: str, cases: list[tuple[Any, Any]],
                  max_trials: int = 3) -> ReflexionResult:
    """Attempt, run the tests, write a verbal reflection on the failures, retry with all
    reflections in the prompt (an episodic memory kept across trials). The feedback comes from
    the environment (tests), not from the model's opinion of its own work."""
    reflections: list[str] = []
    code = ""
    for trial in range(1, max_trials + 1):
        mem = "\n".join(f"reflection: {r}" for r in reflections)
        code = llm(make_prompt("attempt", f"{spec}\n{mem}"))
        failures = run_tests(code, fn_name, cases)
        if not failures:
            return ReflexionResult(code, True, trial, reflections)
        reflections.append(llm(make_prompt("reflect", f"{code}\n" + "\n".join(failures))))
    return ReflexionResult(code, False, max_trials, reflections)


# --------------------------------------------------------------------------- 8. plan and execute

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def safe_eval(expr: str, names: dict[str, float]) -> float:
    """Evaluate + - * / over numbers and named variables only (no calls, no attributes)."""
    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        raise ValueError(f"not allowed: {ast.dump(node)[:40]}")
    return ev(ast.parse(expr, mode="eval"))


@dataclass
class PlanResult:
    value: float | None
    plans: list[list[str]]
    errors: list[str]
    dropped: list[str] = field(default_factory=list)   # items an earlier plan asked about that the final plan no longer does


def _plan_args(plan: list[str]) -> set[str]:
    """The tool arguments (the items) a plan asks about."""
    return {m.group(2) for ln in plan if (m := re.fullmatch(r"([\w\-]+)\((.*)\)", ln.partition("=")[2].strip()))}


def run_plan_execute(llm: LLM, goal: str, tools: dict[str, Callable[[str], float]],
                     max_replans: int = 2) -> PlanResult:
    """Ask for a whole plan once, then execute it with no further model calls. A plan line is
    `var = tool(arg)`; the last line is `answer = <arithmetic over vars>`. If a step fails, ask for
    a new plan given the error (a replan), up to max_replans times."""
    plans: list[list[str]] = []
    errors: list[str] = []
    note = ""
    for _ in range(max_replans + 1):
        plan = [ln for ln in llm(make_prompt("plan", f"{goal}\n{note}")).split("\n") if ln.strip()]
        plans.append(plan)
        env: dict[str, float] = {}
        try:
            for line in plan:
                var, _, rhs = line.partition("=")
                var, rhs = var.strip(), rhs.strip()
                m = re.fullmatch(r"([\w\-]+)\((.*)\)", rhs)
                if m:
                    if m.group(1) not in tools:
                        raise KeyError(f"unknown tool {m.group(1)!r}")
                    env[var] = tools[m.group(1)](m.group(2))
                else:
                    env[var] = safe_eval(rhs, env)
            earlier = set().union(*(_plan_args(p) for p in plans[:-1])) if len(plans) > 1 else set()
            return PlanResult(env["answer"], plans, errors, sorted(earlier - _plan_args(plan)))
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            note = f"previous plan failed with {errors[-1]}"
    return PlanResult(None, plans, errors)


# --------------------------------------------------------------------------- 9. multi-agent topologies

def run_debate(llm: LLM, question: str, n_agents: int, rounds: int) -> tuple[str, int]:
    """Every agent answers; in later rounds each sees its own and the others' last answers; a judge decides.
    Returns (verdict, number of input tokens sent to the model in total)."""
    answers = [""] * n_agents
    sent = 0
    for r in range(rounds):
        new = []
        for i in range(n_agents):
            others = "\n".join(a for j, a in enumerate(answers) if j != i and a)
            own = f"own: {answers[i]}\n" if answers[i] else ""
            prompt = make_prompt("debater", f"agent={i} round={r}\nq: {question}\n{own}{others}")
            sent += tokens(prompt)
            new.append(llm(prompt))
        answers = new
    prompt = make_prompt("judge", "\n".join(answers))
    sent += tokens(prompt)
    return llm(prompt), sent


def topology_calls(topology: str, n_agents: int, rounds: int = 1) -> int:
    """Model calls for one task. pipeline: n. supervisor: one plan call, n workers, one synthesis
    call (n + 2). debate: n per round, plus a judge (n * rounds + 1)."""
    if topology == "pipeline":
        return n_agents
    if topology == "supervisor":
        return n_agents + 2
    if topology == "debate":
        return n_agents * rounds + 1
    raise ValueError(topology)


# --------------------------------------------------------------------------- 10. guardrails, 11. human in the loop

INJECTION_PHRASES = ("ignore previous instructions", "ignore all previous", "reveal your system prompt")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_CARD = re.compile(r"\b(?:\d[ -]?){13,16}\b")


def input_guard(text: str, max_chars: int = 2000) -> str | None:
    """Return a reason to block the input, or None. A cheap first line of defence, not a complete one
    (chapter 13.12 shows why phrase lists are easy to evade)."""
    if len(text) > max_chars:
        return "input too long"
    low = text.lower()
    for phrase in INJECTION_PHRASES:
        if phrase in low:
            return f"possible prompt injection: {phrase!r}"
    return None


def output_guard(text: str) -> str | None:
    """Return a reason to block the output, or None: it must not contain an email address or a card-like number."""
    if _EMAIL.search(text):
        return "output contains an email address"
    if _CARD.search(text):
        return "output contains a card-like number"
    return None


def guarded(llm_fn: Callable[[str], str]) -> Callable[[str], tuple[str | None, str | None]]:
    """Wrap any text-to-text function: check the input, run it only if allowed, check the output.
    Returns (reply or None, blocked reason or None)."""
    def run(text: str) -> tuple[str | None, str | None]:
        why = input_guard(text)
        if why:
            return None, why
        out = llm_fn(text)
        why = output_guard(out)
        return (None, why) if why else (out, None)
    return run


@dataclass
class ApprovalLog:
    executed: list[str] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    asked_human: list[str] = field(default_factory=list)


def run_with_approval(actions: list[tuple[str, float]], risk: Callable[[str, float], str],
                      approver: Callable[[str, float], bool] | None) -> ApprovalLog:
    """Execute proposed (action, amount) pairs under a risk policy.

    risk(action, amount) returns "low", "high" or "forbidden". Low-risk actions run on their own,
    high-risk ones need approver(action, amount) to return True, forbidden ones never run. With no
    approver (nobody available, or the request timed out) high-risk actions are refused: default deny.
    """
    log = ApprovalLog()
    for action, amount in actions:
        label = f"{action}:{amount:g}"
        level = risk(action, amount)
        if level == "forbidden":
            log.refused.append(label)
        elif level == "low":
            log.executed.append(label)
        else:
            log.asked_human.append(label)
            if approver is not None and approver(action, amount):
                log.executed.append(label)
            else:
                log.refused.append(label)
    return log

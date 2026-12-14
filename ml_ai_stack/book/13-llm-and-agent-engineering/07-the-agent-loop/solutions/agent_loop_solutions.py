"""Reference solutions for the chapter 13.7 exercises.

Exercise 2 (written part). inₖ = P + a₁ + ... + aₖ₋₁, so for constant a the
total over n steps is n*P + a*n*(n-1)/2. Doubling n doubles the first term and
roughly quadruples the second, so cost grows faster than linearly: halving the
number of steps (shorter plans, batched calls) saves more than half the input
tokens once the transcript dominates.

Exercise 4 (written part). Under greedy decoding or a deterministic policy the
same prompt gives the same failure, so a retry must change the input. The note
is part of the task, so it is resent on every later step of the new run: its
cost is its length times the number of steps.

Exercise 5 (written part). A failure inside a batch must not discard the rest:
each item gets its own line, an error line is still an observation, and the
model decides what to redo. Retries and repeat counting should work per item,
not per batch.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Callable

from agent_loop import (AgentResult, AgentTool, FormatError, Message, Step, execute, parse_reply,
                        run_agent, system_prompt)


# Exercise 1 -------------------------------------------------------------------

def stop_reason_counts(make_model: Callable[[], Callable], tasks: list[tuple[str, str]],
                       tools: list[AgentTool], **kwargs) -> Counter:
    """Count how the runs over `tasks` ended."""
    return Counter(run_agent(make_model(), task, tools, **kwargs).stop_reason for task, _ in tasks)


# Exercise 2 -------------------------------------------------------------------

def predicted_input_tokens(first_prompt_tokens: int, additions: list[int]) -> list[int]:
    """Prompt size at each step: the first prompt, then plus what each step added."""
    sizes = [first_prompt_tokens]
    for a in additions:
        sizes.append(sizes[-1] + a)
    return sizes


def total_input_tokens(prompt_tokens: int, added_per_step: int, steps: int) -> int:
    """n*P + a*n*(n-1)/2: input tokens of an n-step run when every step adds `a` tokens."""
    return steps * prompt_tokens + added_per_step * steps * (steps - 1) // 2


# Exercise 3 -------------------------------------------------------------------

class ScriptedModel:
    """Returns fixed replies in order and remembers every transcript it was shown."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.seen: list[list[Message]] = []

    def __call__(self, messages: list[Message]) -> str:
        self.seen.append([dict(m) for m in messages])
        return self.replies[len(self.seen) - 1]


def truncated_observation(length: int, max_observation_chars: int = 300) -> str:
    """The observation the model sees after a tool returns `length` characters."""
    tool = AgentTool("dump", "Return a long text.", {}, lambda: "x" * length)
    model = ScriptedModel(['Thought: dump it.\nAction: dump\nAction Input: {}',
                           "Thought: done.\nFinal Answer: ok"])
    run_agent(model, "task", [tool], max_observation_chars=max_observation_chars)
    return model.seen[1][-1]["content"].removeprefix("Observation: ")


# Exercise 4 -------------------------------------------------------------------

def run_with_reflection(make_model: Callable[[], Callable], task: str, tools: list[AgentTool],
                        attempts: int = 2, **kwargs) -> list[AgentResult]:
    """Run up to `attempts` times; after a run without an answer, add a note to the task."""
    results: list[AgentResult] = []
    current = task
    for _ in range(attempts):
        result = run_agent(make_model(), current, tools, **kwargs)
        results.append(result)
        if result.answer is not None:
            break
        called = [s["tool"] for s in result.trace if s.get("kind") == "tool"]
        current = (f"{task}\nNote from an earlier attempt: it stopped with '{result.stop_reason}' "
                   f"after calling {', '.join(called) or 'no tools'}. Do not repeat a call that failed.")
    return results


# Exercise 5 -------------------------------------------------------------------

def run_batched(model: Callable[[list[Message]], str], task: str, tools: list[AgentTool],
                max_steps: int = 8) -> tuple[str | None, int]:
    """A ReAct loop whose Action Input may be a JSON list: one call per item."""
    registry = {t.name: t for t in tools}
    messages = [{"role": "system", "content": system_prompt(tools)}, {"role": "user", "content": task}]
    for calls in range(1, max_steps + 1):
        reply = model(messages)
        messages.append({"role": "assistant", "content": reply})
        try:
            step = parse_reply(reply)     # a JSON list in Action Input parses fine
        except FormatError as e:
            messages.append({"role": "user", "content": f"Observation: Format error: {e}."})
            continue
        if step.final_answer is not None:
            return step.final_answer, calls
        items = step.action_input if isinstance(step.action_input, list) else [step.action_input]
        lines = []
        for i, args in enumerate(items, 1):
            obs, _, _ = execute(registry, step.action, args, 0, 0.0, lambda s: None)
            lines.append(f"{i}) {obs}")
        messages.append({"role": "user", "content": "Observation: " + "\n".join(lines)})
    return None, max_steps


def batch_demo_replies(ids: list[int]) -> list[str]:
    """What a model that batches would write for 'total of these orders': lookups, sum, answer."""
    return [
        "Thought: look up all orders at once.\nAction: lookup_order\nAction Input: "
        + json.dumps([{"order_id": i} for i in ids]),
        "Thought: add them.\nAction: calculate\nAction Input: {\"expression\": \"40 + 25.5 + 7.25\"}",
        "Thought: done.\nFinal Answer: 72.75 USD",
    ]

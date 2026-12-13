"""Agent failure taxonomy and efficiency (chapter 13.13). Runs of the ReAct agent of chapter 13.7 with planted faults are
classified step by step into the failure types of the agent-evaluation literature, and compared with a scripted baseline."""
from __future__ import annotations

import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

_LOOP = Path(__file__).resolve().parents[2] / "07-the-agent-loop" / "src"
if str(_LOOP) not in sys.path:
    sys.path.append(str(_LOOP))
from agent_loop import FakeAgentModel, ORDERS, check_args, estimate_tokens, is_success, make_tools, run_agent  # noqa: E402

TYPES = ["invalid_tool", "invalid_params", "wrong_value", "goal_failure", "over_budget", "reflection_error"]
ID = re.compile(r"\b(\d{4})\b")


class FaultyModel:
    """The 13.7 fake agent with one planted fault, which stands in for the ways real models go wrong. A fault is either
    transient (it hits the first reply only, and the agent recovers from the error message) or persistent (every reply)."""

    def __init__(self, fault: str | None, persistent: bool = False) -> None:
        self.fault, self.persistent, self.base, self.calls = fault, persistent, FakeAgentModel(stubborn=(fault == "stubborn")), 0

    def __call__(self, messages):
        self.calls += 1
        reply = self.base(messages)
        first = not any(m["role"] == "assistant" for m in messages)
        active = first or self.persistent
        if self.fault == "invalid_tool" and active:
            return reply.replace("lookup_order", "find_order")
        if self.fault == "invalid_params" and active:
            return re.sub(r'"order_id": (\d+)', r'"order_id": "\1"', reply)
        if self.fault == "wrong_value" and active:
            return re.sub(r'"order_id": (\d+)', lambda m: f'"order_id": {1001 if m.group(1) != "1001" else 1002}', reply)
        if self.fault == "bad_math":
            return reply.replace(" + ", " - ") if "calculate" in reply else reply
        if self.fault == "optimistic" and "Final Answer:" in reply and any("Error" in m["content"] for m in messages if m["role"] == "user"):
            return "Thought: Everything looks fine.\nFinal Answer: The total is 0.00 USD."
        return reply


FAULT_MIX = ["none"] * 10 + ["invalid_tool"] * 2 + ["invalid_params"] * 2 + ["wrong_value"] * 2 + ["stubborn"] + ["optimistic"] * 2 + ["bad_math"] * 2


def pick_fault(i: int) -> tuple[str | None, bool]:
    h = int(hashlib.sha256(str(i).encode()).hexdigest()[:8], 16)
    f = FAULT_MIX[h % len(FAULT_MIX)]
    return (None if f == "none" else f), bool((h >> 8) % 2)


def classify_run(result, task: str, gold: str, tool_names: set[str]) -> dict:
    """Label every tool step and the run. Step labels: ok, invalid_tool, invalid_params, wrong_value, tool_error. Run labels
    (several can apply): the step failures above, goal_failure (finished with a wrong answer), over_budget (a guard stopped
    the run), reflection_error (it claimed an answer although a tool had reported an error)."""
    wanted = {int(x) for x in ID.findall(task)}
    tools = {t.name: t for t in make_tools()}
    step_labels = []
    for s in result.trace:
        if s.get("kind") != "tool":
            continue
        if s["tool"] not in tool_names:
            step_labels.append("invalid_tool")
        elif check_args(tools[s["tool"]], s["args"]):
            step_labels.append("invalid_params")
        elif s["tool"] == "lookup_order" and s["args"]["order_id"] not in wanted:
            step_labels.append("wrong_value")
        elif s.get("is_error"):
            step_labels.append("tool_error")
        else:
            step_labels.append("ok")
    labels = set(l for l in step_labels if l in TYPES)
    if result.stop_reason in ("max_steps", "token_budget", "repeated_action", "format_errors"):
        labels.add("over_budget")
    elif not is_success(result, gold):
        errors_seen = any(s.get("is_error") for s in result.trace)
        labels.add("reflection_error" if errors_seen and result.answer and "could not" not in result.answer else "goal_failure")
        if "reflection_error" not in labels and "goal_failure" not in labels:
            labels.add("goal_failure")
    return {"steps": step_labels, "labels": labels, "n_steps": len(result.trace)}


def scripted_steps(task: str) -> int:
    """The minimum a person following a script would do: one lookup per order (stopping at an order that does not exist),
    one sum if several orders were found, one conversion if not USD, and writing the answer."""
    ids = [int(x) for x in ID.findall(task)]
    cur = next((c for c in ("EUR", "GBP") if c in task.upper()), "USD")
    if any(i not in ORDERS for i in ids):
        return next(k for k, i in enumerate(ids) if i not in ORDERS) + 1 + 1
    return len(ids) + (1 if len(ids) > 1 else 0) + (1 if cur != "USD" else 0) + 1


def run_suite(n: int = 120, seed: int = 0):
    import numpy as np
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        ids = sorted(int(x) for x in rng.choice(sorted(ORDERS), size=int(rng.integers(1, 4)), replace=False))
        if rng.random() < 0.25:
            ids.append(1009)
        cur = str(rng.choice(["USD", "EUR", "GBP"]))
        names = f"order {ids[0]}" if len(ids) == 1 else "orders " + ", ".join(map(str, ids[:-1])) + f" and {ids[-1]}"
        task = f"What is the total of {names} in {cur}?"
        gold_run = run_agent(FakeAgentModel(), task, make_tools())
        gold = gold_run.answer
        fault, persistent = pick_fault(i)
        res = run_agent(FaultyModel(fault, persistent), task, make_tools())
        out.append({"task": task, "fault": fault, "persistent": persistent, "gold": gold, "result": res})
    return out


def failure_report(runs: list[dict], tool_names: set[str]) -> dict:
    """Run-level rates per type, step-level rates, and efficiency against the scripted baseline."""
    run_counts, step_counts, steps_total = Counter(), Counter(), 0
    extra_steps, tokens, ok_runs = [], [], 0
    for r in runs:
        c = classify_run(r["result"], r["task"], r["gold"], tool_names)
        for lab in c["labels"]:
            run_counts[lab] += 1
        step_counts.update(c["steps"])
        steps_total += len(c["steps"])
        success = is_success(r["result"], r["gold"])
        ok_runs += success
        extra_steps.append(c["n_steps"] / scripted_steps(r["task"]))
        tokens.append(r["result"].input_tokens + r["result"].output_tokens)
    n = len(runs)
    return {"success": ok_runs / n, "run_rates": {t: run_counts[t] / n for t in TYPES},
            "step_rates": {k: v / max(steps_total, 1) for k, v in step_counts.items()},
            "steps_vs_script": sum(extra_steps) / n, "scripted_mean": sum(scripted_steps(r["task"]) for r in runs) / n, "tokens_per_task": sum(tokens) / n,
            "mean_steps": sum(len(r["result"].trace) for r in runs) / n}

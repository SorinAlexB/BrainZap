"""Which tools earn their place (chapter 13.6): usage frequencies and tool-transition probabilities from agent logs, and an
ablation that removes each tool and measures the success it costs. The agent is the ReAct loop and fake model of chapter
13.7, so this chapter can read its logs without re-implementing them."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_LOOP = Path(__file__).resolve().parents[2] / "07-the-agent-loop" / "src"
if str(_LOOP) not in sys.path:
    sys.path.append(str(_LOOP))
from agent_loop import AgentTool, FakeAgentModel, ORDERS, is_success, make_tools, run_agent  # noqa: E402

START, END = "<start>", "<end>"


def extra_tool() -> AgentTool:
    """A tool that no task here needs: a candidate for removal."""
    return AgentTool("get_time", "Get the current time of day.", {"zone": "string"}, lambda zone: "12:00")


def make_tasks(n: int, seed: int = 0) -> list[str]:
    """Random 'total of orders ... in CUR' questions; one task in ten names an order that does not exist."""
    rng = np.random.default_rng(seed)
    tasks = []
    for _ in range(n):
        ids = sorted(int(i) for i in rng.choice(sorted(ORDERS), size=int(rng.integers(1, 4)), replace=False))
        if rng.random() < 0.1:
            ids.append(1009)
        cur = str(rng.choice(["USD", "EUR", "GBP"]))
        names = f"order {ids[0]}" if len(ids) == 1 else "orders " + ", ".join(map(str, ids[:-1])) + f" and {ids[-1]}"
        tasks.append(f"What is the total of {names} in {cur}?")
    return tasks


def run_all(tasks: list[str], tools: list[AgentTool]) -> list:
    return [run_agent(FakeAgentModel(), t, tools) for t in tasks]


def tool_sequence(result) -> list[str]:
    return [s["tool"] for s in result.trace if s.get("kind") == "tool"]


def usage_frequencies(results: list, tool_names: list[str]) -> dict[str, dict[str, float]]:
    """Per tool: the share of tasks that call it at least once and the mean number of calls per task."""
    seqs = [tool_sequence(r) for r in results]
    return {name: {"tasks_using": float(np.mean([name in s for s in seqs])), "calls_per_task": float(np.mean([s.count(name) for s in seqs]))}
            for name in tool_names}


def transition_matrix(results: list, tool_names: list[str]) -> tuple[list[str], np.ndarray]:
    """P(next | current) over the states START, the tools and END; each row with any outgoing step sums to 1."""
    states = [START] + tool_names + [END]
    idx = {s: i for i, s in enumerate(states)}
    counts = np.zeros((len(states), len(states)))
    for r in results:
        seq = [START] + tool_sequence(r) + [END]
        for a, b in zip(seq[:-1], seq[1:]):
            counts[idx[a], idx[b]] += 1
    rows = counts.sum(1, keepdims=True)
    return states, np.divide(counts, rows, out=np.zeros_like(counts), where=rows > 0)


def baseline_answers(tasks: list[str], tools: list[AgentTool]) -> list[str | None]:
    return [r.answer for r in run_all(tasks, tools)]


def ablation(tasks: list[str], tools: list[AgentTool]) -> dict[str, dict[str, float]]:
    """Success of the full tool set, then of the set with each tool removed in turn. A run counts as a success when it gives
    the same final answer as the full tool set. The drop is the success lost without that tool."""
    gold = baseline_answers(tasks, tools)
    out = {"(all tools)": {"success": 1.0, "drop": 0.0}}
    for t in tools:
        rest = [x for x in tools if x.name != t.name]
        got = [r.answer for r in run_all(tasks, rest)]
        s = float(np.mean([a is not None and a == g for a, g in zip(got, gold)]))
        out[f"without {t.name}"] = {"success": s, "drop": 1.0 - s}
    return out


def all_tools() -> list[AgentTool]:
    return make_tools() + [extra_tool()]

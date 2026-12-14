import numpy as np
import pytest

from tool_selection import (END, START, ablation, all_tools, make_tasks, run_all, tool_sequence, transition_matrix,
                            usage_frequencies)
from agent_loop import TASKS, FakeAgentModel, is_success, run_agent

TOOLS = all_tools()
NAMES = [t.name for t in TOOLS]
TASKS_100 = make_tasks(60, seed=1)
RESULTS = run_all(TASKS_100, TOOLS)


def test_agent_still_solves_the_chapter_13_7_tasks_with_the_extra_tool():
    assert all(is_success(run_agent(FakeAgentModel(), t, TOOLS), g) for t, g in TASKS)


def test_transition_rows_sum_to_one_or_zero_and_end_never_leaves():
    states, P = transition_matrix(RESULTS, NAMES)
    assert P.shape == (len(NAMES) + 2, len(NAMES) + 2)
    for s, row in zip(states, P):
        assert row.sum() == pytest.approx(1.0) or row.sum() == 0
    assert P[states.index(END)].sum() == 0 and P[states.index("get_time")].sum() == 0
    assert P[states.index(START), states.index("lookup_order")] == 1.0


def test_transition_matrix_on_a_hand_case():
    class R:  # a result with a hand-made trace
        def __init__(self, tools): self.trace = [{"kind": "tool", "tool": t} for t in tools] + [{"kind": "final"}]
    states, P = transition_matrix([R(["a", "b"]), R(["a"]), R(["a", "b"])], ["a", "b"])
    i = states.index
    assert P[i("a"), i("b")] == pytest.approx(2 / 3) and P[i("a"), i(END)] == pytest.approx(1 / 3)
    assert P[i("b"), i(END)] == 1.0 and P[i(START), i("a")] == 1.0


def test_usage_frequencies_count_calls_and_tasks():
    u = usage_frequencies(RESULTS, NAMES)
    assert u["lookup_order"]["tasks_using"] == 1.0 and u["get_time"]["calls_per_task"] == 0.0
    assert u["lookup_order"]["calls_per_task"] > 1.0


def test_ablation_table_shape_and_expected_drops():
    tasks = make_tasks(30, seed=2)
    ab = ablation(tasks, TOOLS)
    assert list(ab) == ["(all tools)"] + [f"without {n}" for n in NAMES]
    assert ab["without get_time"]["drop"] == 0.0
    assert ab["without lookup_order"]["drop"] == 1.0
    assert 0.0 < ab["without convert_currency"]["drop"] < 1.0 and 0.0 < ab["without calculate"]["drop"] < 1.0
    for r in ab.values():
        assert r["success"] + r["drop"] == pytest.approx(1.0)


def test_tasks_are_reproducible_and_include_missing_orders():
    assert make_tasks(20, seed=3) == make_tasks(20, seed=3)
    assert any("1009" in t for t in make_tasks(100, seed=1))

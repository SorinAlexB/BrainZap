import json
from collections import Counter

import pytest

from agent_loop import (ORDERS, TASKS, AgentTool, FakeAgentModel, FormatError, TransientToolError,
                        check_args, estimate_tokens, execute, flaky, format_trace, is_success,
                        lookup_order, make_tools, parse_reply, run_agent, to_eval_trace)
from agent_loop_solutions import (ScriptedModel, batch_demo_replies, predicted_input_tokens,
                                  run_batched, run_with_reflection, stop_reason_counts,
                                  total_input_tokens, truncated_observation)

TOOLS = make_tools()
REGISTRY = {t.name: t for t in TOOLS}


def test_parse_action_and_final():
    s = parse_reply('Thought: look\nAction: lookup_order\nAction Input: {"order_id": 1001}')
    assert (s.thought, s.action, s.action_input, s.final_answer) == ("look", "lookup_order", {"order_id": 1001}, None)
    f = parse_reply("Thought: ok\nFinal Answer: 42\nand more lines")
    assert f.final_answer == "42\nand more lines" and f.action is None


@pytest.mark.parametrize("reply, fragment", [
    ("just prose", "no 'Action:'"),
    ("Thought: x\nAction: calculate", "Action Input"),
    ("Thought: x\nAction: calculate\nAction Input: {expression: 1}", "not valid JSON"),
    ("", "no 'Action:'"),
])
def test_parse_errors_are_format_errors(reply, fragment):
    with pytest.raises(FormatError, match=fragment):
        parse_reply(reply)


def test_check_args_types_and_booleans():
    t = REGISTRY["convert_currency"]
    assert check_args(t, {"amount": 5, "source": "USD", "target": "EUR"}) == []
    assert check_args(t, {"amount": 5.5, "source": "USD", "target": "EUR"}) == []
    assert any("'amount' must be number" in e for e in check_args(t, {"amount": True, "source": "USD", "target": "EUR"}))
    assert check_args(t, [1]) == ["arguments must be a JSON object"]
    errs = check_args(t, {"amount": 1, "source": "USD", "extra": 1})
    assert "missing argument 'target'" in errs and "unexpected argument 'extra'" in errs


def test_execute_never_raises_and_classifies_errors():
    sleeps: list[float] = []
    ok = execute(REGISTRY, "lookup_order", {"order_id": 1001}, 2, 0.5, sleeps.append)
    assert ok == ("Order 1001: total 40.00 USD, status shipped.", False, 0) and sleeps == []
    obs, err, used = execute(REGISTRY, "lookup_order", {"order_id": 5}, 2, 0.5, sleeps.append)
    assert err and used == 0 and "no order with id 5" in obs and sleeps == []      # permanent: no retry
    obs, err, _ = execute(REGISTRY, "nope", {}, 2, 0.5, sleeps.append)
    assert err and "unknown tool 'nope'" in obs
    obs, err, _ = execute(REGISTRY, "calculate", {"expression": "__import__('os')"}, 2, 0.5, sleeps.append)
    assert err and "only numbers" in obs


def test_backoff_doubles_and_gives_up():
    delays: list[float] = []
    tool = {"t": AgentTool("t", "d", {"order_id": "integer"}, flaky(lookup_order, 2))}
    assert execute(tool, "t", {"order_id": 1001}, 3, 0.5, delays.append)[1:] == (False, 2)
    assert delays == [0.5, 1.0]
    delays.clear()
    tool = {"t": AgentTool("t", "d", {"order_id": "integer"}, flaky(lookup_order, 99))}
    obs, err, used = execute(tool, "t", {"order_id": 1001}, 3, 0.5, delays.append)
    assert err and used == 3 and "gave up after 4 attempts" in obs and delays == [0.5, 1.0, 2.0]


def test_flaky_counts_failures():
    f = flaky(lambda: "ok", 2)
    for _ in range(2):
        with pytest.raises(TransientToolError):
            f()
    assert f() == "ok"


def test_task_set_succeeds_and_trace_is_consistent():
    for task, gold in TASKS:
        r = run_agent(FakeAgentModel(), task, TOOLS)
        assert r.stop_reason == "final_answer" and is_success(r, gold), task
        assert [s["step"] for s in r.trace] == list(range(1, len(r.trace) + 1))
        assert r.trace[-1]["kind"] == "final"
        # one assistant message per step, and one observation per non-final step
        assert sum(m["role"] == "assistant" for m in r.messages) == len(r.trace)
        assert sum(m["content"].startswith("Observation: ") for m in r.messages) == len(r.trace) - 1


def test_numbers_match_independent_arithmetic():
    r = run_agent(FakeAgentModel(), "What is the total of orders 1001, 1002 and 1004 in GBP?", TOOLS)
    expected = (ORDERS[1001] + ORDERS[1002] + ORDERS[1004]) / 1.25
    assert f"{expected:.2f} GBP" in r.answer


def test_input_tokens_grow_every_step_and_match_transcript():
    r = run_agent(FakeAgentModel(), TASKS[4][0], TOOLS)
    ins = [s["input_tokens"] for s in r.trace]
    assert ins == sorted(ins) and len(set(ins)) == len(ins)
    # the prompt at step k is the sum of the estimates of the first 2k messages
    for k, s in enumerate(r.trace):
        assert s["input_tokens"] == sum(estimate_tokens(m["content"]) for m in r.messages[:2 + 2 * k])
    assert r.input_tokens == sum(ins)


def test_each_guard_has_its_stop_reason():
    task_missing = TASKS[5][0]
    r = run_agent(FakeAgentModel(stubborn=True), task_missing, TOOLS)
    assert r.stop_reason == "repeated_action" and r.answer is None and len(r.trace) == 4
    r = run_agent(FakeAgentModel(stubborn=True), task_missing, TOOLS, repeat_limit=None)
    assert r.stop_reason == "max_steps" and len(r.trace) == 8
    r = run_agent(FakeAgentModel(), TASKS[2][0], TOOLS, max_steps=3)
    assert r.stop_reason == "max_steps" and len(r.trace) == 3
    r = run_agent(FakeAgentModel(sloppy_first=True), TASKS[0][0], TOOLS, max_format_errors=0)
    assert r.stop_reason == "format_errors" and len(r.trace) == 1
    r = run_agent(FakeAgentModel(sloppy_first=True), TASKS[0][0], TOOLS)
    assert r.stop_reason == "final_answer" and r.trace[0]["kind"] == "format_error"
    r = run_agent(FakeAgentModel(), TASKS[2][0], TOOLS, max_total_tokens=600)
    assert r.stop_reason == "token_budget" and r.input_tokens + r.output_tokens <= 600


def test_token_budget_is_never_exceeded_before_a_call():
    for budget in (200, 400, 800, 1600):
        r = run_agent(FakeAgentModel(), TASKS[4][0], TOOLS, max_total_tokens=budget)
        assert r.input_tokens + r.output_tokens <= budget or r.stop_reason == "final_answer"


def test_model_is_called_once_per_step():
    m = FakeAgentModel()
    r = run_agent(m, TASKS[3][0], TOOLS)
    assert m.calls == len(r.trace) == 4


def test_eval_trace_shape_and_invalid_args_flag():
    r = run_agent(FakeAgentModel(), TASKS[1][0], TOOLS)
    t = to_eval_trace(r, True)
    assert t["success"] is True and [s["tool"] for s in t["steps"]] == ["lookup_order", "convert_currency"]
    assert all(s["valid_args"] for s in t["steps"]) and t["cost"] == r.input_tokens + r.output_tokens
    bad = ScriptedModel(['Thought: x\nAction: calculate\nAction Input: {"wrong": 1}', "Thought: y\nFinal Answer: z"])
    t = to_eval_trace(run_agent(bad, "q", TOOLS), False)
    assert t["steps"] == [{"tool": "calculate", "valid_args": False}]


def test_format_trace_has_one_line_per_step():
    r = run_agent(FakeAgentModel(), TASKS[1][0], TOOLS)
    assert len(format_trace(r).splitlines()) == len(r.trace)


# ---- exercise solutions ----------------------------------------------------------------------

def test_ex1_stop_reason_counts():
    assert stop_reason_counts(FakeAgentModel, TASKS, TOOLS) == Counter(final_answer=6)
    assert stop_reason_counts(lambda: FakeAgentModel(stubborn=True), TASKS, TOOLS) == Counter(
        final_answer=5, repeated_action=1)
    assert stop_reason_counts(FakeAgentModel, TASKS, TOOLS, max_steps=2) == Counter(max_steps=5, final_answer=1)


def test_ex2_token_prediction():
    r = run_agent(FakeAgentModel(), TASKS[4][0], TOOLS)
    ins = [s["input_tokens"] for s in r.trace]
    additions = [b - a for a, b in zip(ins, ins[1:])]
    assert predicted_input_tokens(ins[0], additions) == ins
    assert total_input_tokens(100, 30, 1) == 100
    assert total_input_tokens(100, 30, 4) == sum(100 + 30 * k for k in range(4))
    # doubling the steps more than doubles the input tokens
    assert total_input_tokens(100, 30, 20) > 2 * total_input_tokens(100, 30, 10)


def test_ex3_truncation_and_format_feedback():
    obs = truncated_observation(1000)
    assert obs == "x" * 300 + " ...[truncated]"
    assert truncated_observation(10) == "x" * 10
    model = ScriptedModel(["no format at all", "Thought: ok\nFinal Answer: fine"])
    r = run_agent(model, "q", TOOLS)
    assert r.answer == "fine" and model.seen[1][-1]["content"].startswith("Observation: Format error")
    assert len(model.seen[1]) == len(model.seen[0]) + 2


def test_ex4_reflection_changes_the_second_attempt():
    made = []

    def make_model():
        m = FakeAgentModel(stubborn=not made)       # stubborn on the first attempt only
        made.append(m)
        return m

    results = run_with_reflection(make_model, TASKS[5][0], TOOLS, attempts=3)
    assert [r.stop_reason for r in results] == ["repeated_action", "final_answer"]
    second_task = results[1].messages[1]["content"]
    assert second_task.startswith(TASKS[5][0]) and "repeated_action" in second_task
    assert not any(ch.isdigit() for ch in second_task[len(TASKS[5][0]):])      # the note has no numbers
    assert len(run_with_reflection(FakeAgentModel, TASKS[0][0], TOOLS)) == 1     # success stops early


def test_ex5_batched_calls():
    answer, calls = run_batched(ScriptedModel(batch_demo_replies([1001, 1002, 1004])), "q", TOOLS)
    assert answer == "72.75 USD" and calls == 3
    model = ScriptedModel(batch_demo_replies([1001, 1002, 1009]))
    run_batched(model, "q", TOOLS)
    obs = model.seen[1][-1]["content"]
    assert obs.splitlines()[0].startswith("Observation: 1) Order 1001")
    assert "3) Error: no order with id 1009" in obs and "2) Order 1002" in obs      # one failure, rest kept
    assert run_batched(ScriptedModel(["nonsense"] * 3), "q", TOOLS, max_steps=3) == (None, 3)

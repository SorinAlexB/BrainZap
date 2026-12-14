import json
import time
from dataclasses import replace

import pytest

from tool_use import (REFUNDS, REQUESTS, FakeToolModel, ToolExecutor, calculate, fill_arguments,
                      lookup_order, make_shop_tools, python_type_to_schema, run_tool_turn,
                      safe_eval, score_first_calls, tool_from_function, validate_args)
from tool_use_solutions import (WEATHER_SCHEMA, IdempotentExecutor, TimeoutExecutor, args_key,
                                get_weather, refund_policy, safe_eval_pow, tool_confusion)

TOOLS = make_shop_tools()
SPECS = [t.spec() for t in TOOLS]


def call(name, args, id_="c1"):
    return {"id": id_, "name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}


def test_schema_from_signature():
    schema = tool_from_function(lookup_order).parameters
    assert schema == {"type": "object",
                      "properties": {"order_id": {"type": "integer",
                                                  "description": "the order number, for example 1001"}},
                      "required": ["order_id"], "additionalProperties": False}
    assert python_type_to_schema(list[float]) == {"type": "array", "items": {"type": "number"}}
    with pytest.raises(TypeError):
        python_type_to_schema(dict)


def test_validator_matches_json_schema_rules():
    s = TOOLS[1].parameters        # convert_currency
    assert validate_args({"amount": 5, "source": "USD", "target": "EUR"}, s) == []
    assert validate_args({"amount": True, "source": "USD", "target": "EUR"}, s) == [
        "$.amount: expected number, got boolean"]
    assert validate_args({"amount": "5", "source": "usd", "target": "EUR", "x": 1}, s) == [
        "$.amount: expected number, got string", "$.source: 'usd' is not one of ['USD', 'EUR', 'GBP']",
        "$: unexpected property 'x'"]
    assert validate_args({"order_id": 3.0}, TOOLS[0].parameters) == []       # 3.0 is an integer in JSON
    assert validate_args({}, TOOLS[0].parameters) == ["$: missing required property 'order_id'"]
    assert validate_args([1, "a"], {"type": "array", "items": {"type": "integer"}}) == [
        "$[1]: expected integer, got string"]


def test_executor_turns_every_failure_into_a_result():
    ex = ToolExecutor(TOOLS)
    cases = [(call("nope", {}), "unknown tool"), (call("lookup_order", "{order_id: 1}"), "not valid JSON"),
             (call("lookup_order", {"order_id": "1001"}), "expected integer"),
             (call("lookup_order", {"order_id": 999}), "no order with id 999"),
             (call("refund_order", {"order_id": 1001, "amount": 1.0}), "not approved")]
    for c, fragment in cases:
        r = ex.execute(c)
        assert r["is_error"] and fragment in r["content"] and r["tool_call_id"] == "c1"
    ok = ex.execute(call("lookup_order", {"order_id": 1001}))
    assert not ok["is_error"] and ok["content"].startswith("Order 1001: shipped")
    long = ToolExecutor(TOOLS, max_result_chars=10).execute(call("lookup_order", {"order_id": 1001}))
    assert long["content"].startswith("Order 1001") and "truncated" in long["content"]


def test_side_effects_need_approval():
    before = len(REFUNDS)
    ToolExecutor(TOOLS).execute(call("refund_order", {"order_id": 1001, "amount": 5.0}))
    assert len(REFUNDS) == before
    r = ToolExecutor(TOOLS, confirm=lambda n, a: True).execute(call("refund_order", {"order_id": 1001, "amount": 5.0}))
    assert not r["is_error"] and len(REFUNDS) == before + 1


def test_safe_eval_matches_python_and_rejects_code():
    for expr in ["1 + 2 * 3", "(40 + 25.5) / 2", "-3 - -4", "2 * (3 + 4) / 7"]:
        assert safe_eval(expr) == pytest.approx(eval(expr))
    for bad in ["__import__('os')", "2 ** 3", "x + 1", "'a' * 3"]:
        with pytest.raises(ValueError):
            safe_eval(bad)
    assert calculate("17 * 23") == "391"


def test_fake_model_and_round_trip():
    assert score_first_calls(FakeToolModel(), TOOLS) == {"tool_accuracy": 1.0, "exact_call_accuracy": 1.0}
    assert fill_arguments("Convert 1,200 USD to EUR", TOOLS[1].parameters)["amount"] == "1,200"
    answer, msgs = run_tool_turn(FakeToolModel(), [{"role": "user", "content": "Convert 1,200 USD to EUR"}],
                                 ToolExecutor(TOOLS))
    assert answer == "1200.00 USD = 1090.91 EUR"
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    answer, msgs = run_tool_turn(FakeToolModel(), [{"role": "user", "content": "Status of order 1001 and order 1002"}],
                                 ToolExecutor(TOOLS))
    assert len(msgs[1]["tool_calls"]) == 2 and "1001" in answer and "1002" in answer
    none = FakeToolModel(tool_choice="none")([{"role": "user", "content": "Convert 5 USD to EUR"}], SPECS)
    assert none["tool_calls"] == []
    forced = FakeToolModel(tool_choice="calculate")([{"role": "user", "content": "Convert 5 USD to EUR"}], SPECS)
    assert forced["tool_calls"][0]["name"] == "calculate"


def test_round_cap_stops_a_model_that_never_answers():
    def always_calls(messages, tools):
        return {"role": "assistant", "content": None, "tool_calls": [call("calculate", {"expression": "1+1"})]}
    answer, msgs = run_tool_turn(always_calls, [{"role": "user", "content": "x"}], ToolExecutor(TOOLS), max_rounds=2)
    assert answer.startswith("Stopped") and sum(m["role"] == "tool" for m in msgs) == 3


def test_exercise_1_schema():
    assert tool_from_function(get_weather).parameters == WEATHER_SCHEMA


def test_exercise_2_pow():
    assert safe_eval_pow("2 ** 10") == 1024
    with pytest.raises(ValueError):
        safe_eval_pow("9 ** 9 ** 9")


def test_exercise_3_confusion():
    good = tool_confusion(FakeToolModel(), TOOLS)
    assert all(want == got for (want, got) in good)
    vague = [replace(t, description="Helper.") for t in TOOLS]
    bad = tool_confusion(FakeToolModel(), vague)
    assert bad[("convert_currency", "none")] == 1
    assert sum(bad.values()) == sum(good.values()) == 11


def test_exercise_4_timeout():
    def slow(seconds: float) -> str:
        """Sleep.

        Args:
            seconds: how long
        """
        time.sleep(seconds)
        return "done"
    ex = TimeoutExecutor([tool_from_function(slow)], timeout_s=0.05)
    assert ex.execute(call("slow", {"seconds": 0.0}))["content"] == "done"
    r = ex.execute(call("slow", {"seconds": 0.3}))
    assert r["is_error"] and "did not finish" in r["content"]


def test_exercise_5_policy_and_idempotency():
    assert refund_policy("refund_order", {"order_id": 1001, "amount": 40.0})
    assert not refund_policy("refund_order", {"order_id": 1002, "amount": 30.0})     # more than the total 25.50
    assert not refund_policy("refund_order", {"order_id": 1003, "amount": 60.0})     # over 50 USD
    ex = IdempotentExecutor(TOOLS, confirm=refund_policy)
    before = len(REFUNDS)
    c = call("refund_order", {"order_id": 1001, "amount": 10.0}, id_="r1")
    assert ex.execute(c) == ex.execute(c)
    assert len(REFUNDS) == before + 1
    assert args_key(call("x", '{"b": 1, "a": 2}')) == args_key(call("x", '{"a": 2, "b": 1}'))

"""Reference solutions for the chapter 13.6 exercises.

Exercise 2 (written part). Python's eval runs any expression, including
`__import__('os').system('...')`, which hands the model (and anyone who can
influence its input, see chapter 13.12) a shell. Even pure arithmetic is not
harmless: 9 ** 9 ** 9 asks for a number with hundreds of millions of digits
and ties up the CPU. A tool should accept the smallest language that does the
job and put limits on the cost of each call.

Exercise 5 (written part). Retries are where duplicate side effects come
from: the network drops the response, the agent cannot tell whether the call
ran, and it calls again. Keying execution on the call id (or a key derived
from the arguments) makes a repeated call return the first result instead of
paying twice.
"""
from __future__ import annotations

import ast
import concurrent.futures
import json
import operator
from collections import Counter
from dataclasses import replace
from typing import Literal

from tool_use import (ORDERS, REQUESTS, FakeToolModel, Tool, ToolExecutor, _OPS,
                      tool_from_function)


# Exercise 1 -------------------------------------------------------------------

def get_weather(city: str, unit: Literal["C", "F"] = "C") -> str:
    """Get the current weather for a city.

    Args:
        city: city name, for example 'Lisbon'
        unit: temperature unit
    """
    return f"18 degrees {unit} in {city} (demo data)"


WEATHER_SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "description": "city name, for example 'Lisbon'"},
        "unit": {"type": "string", "enum": ["C", "F"], "description": "temperature unit",
                 "default": "C"},
    },
    "required": ["city"],
    "additionalProperties": False,
}


# Exercise 2 -------------------------------------------------------------------

def safe_eval_pow(expression: str, max_exponent: float = 100) -> float:
    """safe_eval plus `**`, refusing exponents above `max_exponent` in absolute value."""
    def ev(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            base, exp = ev(node.left), ev(node.right)
            if abs(exp) > max_exponent:
                raise ValueError(f"exponent {exp} is larger than {max_exponent}")
            return operator.pow(base, exp)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")
    return ev(ast.parse(expression, mode="eval").body)


# Exercise 3 -------------------------------------------------------------------

def tool_confusion(model: FakeToolModel, tools: list[Tool],
                   requests=REQUESTS) -> Counter:
    """Counter of (expected tool or 'none', chosen tool or 'none') over first calls."""
    specs = [t.spec() for t in tools]
    counts = Counter()
    for text, expected in requests:
        reply = model([{"role": "user", "content": text}], specs)
        got = [c["name"] for c in reply["tool_calls"]] or ["none"]
        want = [e[0] for e in expected] or ["none"]
        for i in range(max(len(got), len(want))):
            counts[(want[i] if i < len(want) else "none", got[i] if i < len(got) else "none")] += 1
    return counts


# Exercise 4 -------------------------------------------------------------------

class TimeoutExecutor(ToolExecutor):
    """ToolExecutor that gives up on a tool call after `timeout_s` seconds.

    The call runs in a worker thread. Python cannot kill a thread, so a timed-out
    call keeps running in the background; real systems run tools in a separate
    process or service that can be stopped.
    """

    def __init__(self, tools: list[Tool], timeout_s: float = 1.0, **kw):
        super().__init__(tools, **kw)
        self.timeout_s = timeout_s
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        self.tools = {n: replace(t, fn=self._with_timeout(t.fn, n)) for n, t in self.tools.items()}

    def _with_timeout(self, fn, name):
        def run(**args):
            future = self.pool.submit(fn, **args)
            try:
                return future.result(timeout=self.timeout_s)
            except concurrent.futures.TimeoutError:
                raise TimeoutError(f"{name} did not finish within {self.timeout_s} s") from None
        return run


# Exercise 5 -------------------------------------------------------------------

def refund_policy(name: str, args: dict, ask_human=lambda name, args: False) -> bool:
    """Approve refunds up to 50 USD that do not exceed the order total; ask a human otherwise."""
    if name != "refund_order":
        return ask_human(name, args)
    order = ORDERS.get(args["order_id"])
    if order is not None and args["amount"] <= min(50.0, order["total"]):
        return True
    return ask_human(name, args)


class IdempotentExecutor(ToolExecutor):
    """Executes each call id at most once; a repeat returns the stored result."""

    def __init__(self, tools: list[Tool], **kw):
        super().__init__(tools, **kw)
        self.done: dict[str, dict] = {}

    def execute(self, call: dict) -> dict:
        key = call["id"]
        if key not in self.done:
            self.done[key] = super().execute(call)
        return self.done[key]


def args_key(call: dict) -> str:
    """A key from the tool name and canonical arguments, for when ids are not stable."""
    return call["name"] + ":" + json.dumps(json.loads(call["arguments"]), sort_keys=True)

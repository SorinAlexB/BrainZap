"""Tool use (function calling) from scratch for chapter 13.6.

Tool definitions as JSON Schema, schemas derived from Python signatures, an
argument validator, an executor that turns every failure into a message the
model can read, and one request -> tool calls -> results -> answer round trip.

`FakeToolModel` is a deterministic STAND-IN for a chat LLM with tool calling.
It is not a language model. It picks the tool whose name and description share
the most words with each clause of the request, fills arguments from the
request text by type, and, like a real model, sometimes writes a number the
way the user typed it ("1,200") and fixes it when an error message names it.
"""
from __future__ import annotations

import ast
import inspect
import json
import operator
import re
import typing
from dataclasses import dataclass
from typing import Any, Callable, Literal

Message = dict[str, Any]


# ------------------------------------------------------------- tool definitions

@dataclass
class Tool:
    name: str
    description: str
    parameters: dict              # a JSON Schema of type "object"
    fn: Callable[..., Any]
    side_effect: bool = False     # True if calling it changes the world (pays, sends, deletes)

    def spec(self) -> dict:
        """What the model is shown: name, description and parameter schema."""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


_SIMPLE = {int: "integer", float: "number", str: "string", bool: "boolean"}


def python_type_to_schema(annotation: Any) -> dict:
    """JSON Schema for a type hint: int, float, str, bool, Literal[...], list[...]."""
    if annotation in _SIMPLE:
        return {"type": _SIMPLE[annotation]}
    origin = typing.get_origin(annotation)
    if origin is Literal:
        values = list(typing.get_args(annotation))
        return {"type": _SIMPLE[type(values[0])], "enum": values}
    if origin is list:
        (item,) = typing.get_args(annotation)
        return {"type": "array", "items": python_type_to_schema(item)}
    raise TypeError(f"no JSON Schema mapping for {annotation!r}")


def parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Split a docstring into (description, {param: text}) using an 'Args:' section."""
    description, _, args_block = doc.partition("\nArgs:\n")
    params = {}
    for line in args_block.splitlines():
        name, sep, text = line.strip().partition(":")
        if sep and name.isidentifier():
            params[name] = text.strip()
    return " ".join(description.split()), params


def tool_from_function(fn: Callable[..., Any], side_effect: bool = False) -> Tool:
    """Build a Tool from a typed, documented Python function."""
    hints = typing.get_type_hints(fn)
    description, param_docs = parse_docstring(inspect.getdoc(fn) or "")
    properties, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        schema = python_type_to_schema(hints[name])
        if name in param_docs:
            schema["description"] = param_docs[name]
        if p.default is inspect.Parameter.empty:
            required.append(name)
        else:
            schema["default"] = p.default
        properties[name] = schema
    parameters = {"type": "object", "properties": properties, "required": required,
                  "additionalProperties": False}
    return Tool(fn.__name__, description, parameters, fn, side_effect)


# ------------------------------------------------------------- argument validation

def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "integer" if value.is_integer() else "number"
    return {str: "string", list: "array", dict: "object"}.get(type(value), type(value).__name__)


def _type_ok(value: Any, t: str) -> bool:
    actual = _json_type(value)
    return actual == t or (t == "number" and actual == "integer")


def validate_args(value: Any, schema: dict, path: str = "$") -> list[str]:
    """Errors (with JSON paths) for the JSON Schema subset tool schemas use."""
    t = schema.get("type")
    if t is not None and not _type_ok(value, t):
        return [f"{path}: expected {t}, got {_json_type(value)}"]
    errors = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if "minimum" in schema and value < schema["minimum"]:
        errors.append(f"{path}: {value} is less than minimum {schema['minimum']}")
    if "maximum" in schema and value > schema["maximum"]:
        errors.append(f"{path}: {value} is greater than maximum {schema['maximum']}")
    if t == "object":
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required property '{key}'")
        for key, v in value.items():
            if key in props:
                errors += validate_args(v, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties", True) is False:
                errors.append(f"{path}: unexpected property '{key}'")
    if t == "array" and "items" in schema:
        for i, v in enumerate(value):
            errors += validate_args(v, schema["items"], f"{path}[{i}]")
    return errors


# ------------------------------------------------------------- the executor

class ToolExecutor:
    """Runs tool calls. Never raises: every failure becomes an error result.

    A call is {"id", "name", "arguments"}, where arguments is the JSON text the
    model wrote. The result is a tool message {"role": "tool", "tool_call_id",
    "name", "content", "is_error"}. Side-effect tools run only if `confirm`
    (a function of name and arguments, standing in for a human) returns True.
    """

    def __init__(self, tools: list[Tool], max_result_chars: int = 500,
                 confirm: Callable[[str, dict], bool] | None = None):
        self.tools = {t.name: t for t in tools}
        self.max_result_chars = max_result_chars
        self.confirm = confirm
        self.log: list[dict] = []

    def _result(self, call: dict, content: str, is_error: bool) -> Message:
        msg = {"role": "tool", "tool_call_id": call["id"], "name": call["name"],
               "content": content, "is_error": is_error}
        self.log.append({"call": call, "result": msg})
        return msg

    def execute(self, call: dict) -> Message:
        tool = self.tools.get(call["name"])
        if tool is None:
            return self._result(call, f"Error: unknown tool '{call['name']}'. "
                                f"Available tools: {', '.join(self.tools)}", True)
        try:
            args = json.loads(call["arguments"] or "{}")
        except json.JSONDecodeError as e:
            return self._result(call, f"Error: arguments are not valid JSON ({e.msg})", True)
        errors = validate_args(args, tool.parameters)
        if errors:
            return self._result(call, "Error: invalid arguments: " + "; ".join(errors), True)
        if tool.side_effect and not (self.confirm and self.confirm(tool.name, args)):
            return self._result(call, f"Error: {tool.name} changes data and was not approved by the user", True)
        try:
            out = tool.fn(**args)
        except Exception as e:                      # a tool bug must not crash the application
            return self._result(call, f"Error: {e}", True)
        text = out if isinstance(out, str) else json.dumps(out)
        if len(text) > self.max_result_chars:
            text = text[:self.max_result_chars] + f" ...[truncated, {len(text)} chars in total]"
        return self._result(call, text, False)


def run_tool_turn(model: Callable[[list[Message], list[dict]], Message], messages: list[Message],
                  executor: ToolExecutor, max_rounds: int = 3) -> tuple[str, list[Message]]:
    """One user turn: call the model, run any tool calls, feed the results back,
    until the model answers in text or `max_rounds` rounds of tool calls are used."""
    messages = list(messages)
    specs = [t.spec() for t in executor.tools.values()]
    for _ in range(max_rounds + 1):
        reply = model(messages, specs)
        messages.append(reply)
        if not reply.get("tool_calls"):
            return reply["content"], messages
        for call in reply["tool_calls"]:            # parallel calls: run each, in order
            messages.append(executor.execute(call))
    return "Stopped: too many rounds of tool calls.", messages


# ------------------------------------------------------------- demo tools (fictional data)

ORDERS = {
    1001: {"status": "shipped", "date": "2026-03-02", "total": 40.00},
    1002: {"status": "processing", "date": "2026-03-05", "total": 25.50},
    1003: {"status": "delivered", "date": "2026-02-27", "total": 112.80},
}
USD_PER_UNIT = {"USD": 1.00, "EUR": 1.10, "GBP": 1.25}   # fixed demo rates, not real ones
Currency = Literal["USD", "EUR", "GBP"]


def lookup_order(order_id: int) -> str:
    """Look up the status and total of a customer order by its numeric order id.

    Args:
        order_id: the order number, for example 1001
    """
    if order_id not in ORDERS:
        raise ValueError(f"no order with id {order_id}")
    o = ORDERS[order_id]
    return f"Order {order_id}: {o['status']} ({o['date']}), total {o['total']:.2f} USD."


def convert_currency(amount: float, source: Currency, target: Currency) -> str:
    """Convert an amount of money from one currency to another (USD, EUR, GBP) at fixed rates.

    Args:
        amount: the amount in the source currency
        source: currency code to convert from
        target: currency code to convert to
    """
    value = amount * USD_PER_UNIT[source] / USD_PER_UNIT[target]
    return f"{amount:.2f} {source} = {value:.2f} {target}"


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expression: str) -> float:
    """Evaluate + - * / and parentheses on numbers. Anything else is rejected."""
    def ev(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")
    return ev(ast.parse(expression, mode="eval").body)


def calculate(expression: str) -> str:
    """Calculate the value of an arithmetic expression with + - * / and parentheses.

    Args:
        expression: for example '12 * (3 + 4)'
    """
    value = safe_eval(expression)
    return f"{value:g}"


REFUNDS: list[tuple[int, float]] = []


def refund_order(order_id: int, amount: float) -> str:
    """Refund money to the customer for an order. Changes data: needs approval.

    Args:
        order_id: the order number
        amount: amount to refund in USD
    """
    REFUNDS.append((order_id, amount))
    return f"Refunded {amount:.2f} USD on order {order_id}."


def make_shop_tools() -> list[Tool]:
    return [tool_from_function(lookup_order), tool_from_function(convert_currency),
            tool_from_function(calculate), tool_from_function(refund_order, side_effect=True)]


# ------------------------------------------------------------- the fake model

STOPWORDS = set(
    "a an the is are was of to in on at for and or by it its my me i you your what how "
    "much many from one another with as be can could please this that do does which "
    "value example up".split()
)
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
QUOTED = re.compile(r"'([^']*)'|\"([^\"]*)\"")


def content_words(text: str) -> set[str]:
    """Lowercased words minus stopwords, with a crude plural strip ('orders' -> 'order')."""
    out = set()
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in STOPWORDS:
            continue
        out.add(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def tool_words(spec: dict) -> set[str]:
    return content_words(spec["name"].replace("_", " ") + " " + spec["description"])


def split_clauses(text: str) -> list[str]:
    """Split a request into clauses at 'and', '?', ';' and sentence ends."""
    return [c.strip() for c in re.split(r"\band\b|[?;]|\.\s", text) if c.strip()]


def fill_arguments(clause: str, schema: dict, careful: bool = False) -> dict:
    """Fill arguments from text by type, the way a weak model might.

    enum: allowed values in order of appearance. integer/number: a number right
    after a word of the parameter's name ('order 1001' -> order_id), else the
    next unused number; a careless fill copies '1,200' as the string "1,200".
    string: the first quoted span.
    """
    nums = [(m.group(), (re.findall(r"[a-z]+", clause[:m.start()].lower()) or [""])[-1])
            for m in NUMBER.finditer(clause)]
    used, args = set(), {}
    enums_seen = [w for w in re.findall(r"[A-Za-z]+", clause)]
    for name, prop in schema["properties"].items():
        if "enum" in prop:
            for w in list(enums_seen):
                if w.upper() in prop["enum"]:
                    args[name] = w.upper()
                    enums_seen = enums_seen[enums_seen.index(w) + 1:]
                    break
        elif prop.get("type") in ("integer", "number"):
            name_words = set(name.split("_"))
            free = [i for i in range(len(nums)) if i not in used]
            pick = next((i for i in free if nums[i][1] in name_words), free[0] if free else None)
            if pick is None:
                continue
            used.add(pick)
            raw = nums[pick][0]
            if "," in raw and not careful:
                args[name] = raw
            else:
                v = float(raw.replace(",", ""))
                args[name] = int(v) if prop["type"] == "integer" else v
        elif prop.get("type") == "string":
            m = QUOTED.search(clause)
            if m:
                args[name] = m.group(1) if m.group(1) is not None else m.group(2)
    return args


@dataclass
class FakeToolModel:
    """Deterministic stand-in for a tool-calling chat model (see the module docstring).

    tool_choice: "auto" (call a tool when one matches), "none" (never),
    "required" (always call the best-matching tool) or a tool name (always that one).
    """

    tool_choice: str = "auto"
    calls: int = 0

    def __call__(self, messages: list[Message], tools: list[dict]) -> Message:
        self.calls += 1
        if messages[-1]["role"] == "tool":
            return self._after_results(messages, tools)
        text = messages[-1]["content"]
        calls = []
        if self.tool_choice != "none" and tools:
            for clause in split_clauses(text):
                spec = self._choose(clause, tools)
                if spec is not None:
                    args = fill_arguments(clause, spec["parameters"])
                    calls.append({"id": f"call_{self._n_calls(messages) + len(calls) + 1}",
                                  "name": spec["name"], "arguments": json.dumps(args)})
        if not calls:
            return {"role": "assistant", "content": "I have no tool for that, so I cannot look it up.",
                    "tool_calls": []}
        return {"role": "assistant", "content": None, "tool_calls": calls}

    def _choose(self, clause: str, tools: list[dict]) -> dict | None:
        if self.tool_choice not in ("auto", "required"):
            return next((t for t in tools if t["name"] == self.tool_choice), None)
        words = content_words(clause)
        scores = [len(words & tool_words(t)) for t in tools]
        best = max(range(len(tools)), key=lambda i: scores[i])   # first listed tool wins ties
        if scores[best] == 0 and self.tool_choice == "auto":
            return None
        return tools[best]

    @staticmethod
    def _n_calls(messages: list[Message]) -> int:
        return sum(len(m.get("tool_calls") or []) for m in messages if m["role"] == "assistant")

    def _after_results(self, messages: list[Message], tools: list[dict]) -> Message:
        """Fix and retry calls whose arguments were rejected (once), else answer from the results."""
        start = max(i for i, m in enumerate(messages) if m["role"] == "user")
        calls = {c["id"]: c for m in messages[start:] if m["role"] == "assistant"
                 for c in m.get("tool_calls") or []}
        results = [m for m in messages[start:] if m["role"] == "tool"]
        specs = {t["name"]: t for t in tools}
        round_results = []
        for m in reversed(messages):                 # the results of the latest round
            if m["role"] != "tool":
                break
            round_results.insert(0, m)
        retries = []
        for r in round_results:
            call = calls[r["tool_call_id"]]
            if r["is_error"] and "invalid arguments" in r["content"] and not call["id"].endswith("-retry"):
                fixed = fix_number_strings(json.loads(call["arguments"]), specs[call["name"]]["parameters"])
                retries.append({"id": call["id"] + "-retry", "name": call["name"],
                                "arguments": json.dumps(fixed)})
        if retries:
            return {"role": "assistant", "content": None, "tool_calls": retries}
        latest = {}
        for r in results:                            # a retry's result replaces the original's
            latest[r["tool_call_id"].removesuffix("-retry")] = r
        parts = [r["content"] if not r["is_error"] else f"I could not do that: {r['content']}"
                 for r in latest.values()]
        return {"role": "assistant", "content": " ".join(parts), "tool_calls": []}


def fix_number_strings(args: dict, schema: dict) -> dict:
    """What the fake model does after an 'expected number, got string' error:
    parse '1,200' as 1200 for parameters whose schema type is numeric."""
    fixed = dict(args)
    for name, prop in schema["properties"].items():
        if prop.get("type") in ("integer", "number") and isinstance(fixed.get(name), str):
            v = float(fixed[name].replace(",", ""))
            fixed[name] = int(v) if prop["type"] == "integer" else v
    return fixed


# ------------------------------------------------------------- a labelled request set

# (request, expected calls as (tool name, arguments)) for measuring tool choice.
REQUESTS = [
    ("What is the status of order 1001?", [("lookup_order", {"order_id": 1001})]),
    ("Where is my order 1003?", [("lookup_order", {"order_id": 1003})]),
    ("Convert 50 USD to EUR", [("convert_currency", {"amount": 50.0, "source": "USD", "target": "EUR"})]),
    ("How much is 80 GBP in USD?", [("convert_currency", {"amount": 80.0, "source": "GBP", "target": "USD"})]),
    ("Calculate '17 * 23'", [("calculate", {"expression": "17 * 23"})]),
    ("Please calculate '(40 + 25.5) / 2'", [("calculate", {"expression": "(40 + 25.5) / 2"})]),
    ("Status of order 1002 and order 1003", [("lookup_order", {"order_id": 1002}),
                                             ("lookup_order", {"order_id": 1003})]),
    ("Refund 40 USD on order 1001", [("refund_order", {"order_id": 1001, "amount": 40.0})]),
    ("Tell me a joke", []),
    ("What is the capital of France?", []),
]


def score_first_calls(model: FakeToolModel, tools: list[Tool]) -> dict[str, float]:
    """Share of REQUESTS where the first reply picks the right tools, and the
    right tools with exactly the right arguments."""
    specs = [t.spec() for t in tools]
    right_tools = right_args = 0
    for text, expected in REQUESTS:
        reply = model([{"role": "user", "content": text}], specs)
        got = [(c["name"], json.loads(c["arguments"])) for c in reply["tool_calls"]]
        right_tools += [g[0] for g in got] == [e[0] for e in expected]
        right_args += got == expected
    n = len(REQUESTS)
    return {"tool_accuracy": right_tools / n, "exact_call_accuracy": right_args / n}

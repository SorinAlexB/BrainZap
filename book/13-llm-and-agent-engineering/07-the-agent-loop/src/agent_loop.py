"""The agent loop from scratch for chapter 13.7.

A ReAct-style loop (Thought / Action / Action Input / Observation, then Final
Answer), with the guards a real agent needs: a step limit, a format-error
budget, repeated-action detection, retries with exponential backoff for
transient tool errors, truncated observations, and a trace of every step.

`FakeAgentModel` is a deterministic STAND-IN for an LLM. It is a hand-written
policy, not a language model. Like a real model it is stateless: on every call
it re-reads the whole transcript to decide the next step. Switches make it
misbehave in ways real models do (a malformed first reply, retrying a failing
call forever).
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

Message = dict[str, str]


def estimate_tokens(text: str) -> int:
    """Rule of thumb for English: about 4 characters per token (chapter 13.14)."""
    return math.ceil(len(text) / 4)


# ------------------------------------------------------------- tools

class TransientToolError(Exception):
    """A failure worth retrying: a timeout, a rate limit, a dropped connection."""


@dataclass
class AgentTool:
    name: str
    description: str
    params: dict[str, str]          # argument name -> JSON type ("integer", "number", "string")
    fn: Callable[..., Any]

    def render(self) -> str:
        args = ", ".join(f'"{k}": {v}' for k, v in self.params.items())
        return f"- {self.name}: {self.description} Arguments: {{{args}}}"


_TYPES = {"integer": (int,), "number": (int, float), "string": (str,)}


def check_args(tool: AgentTool, args: Any) -> list[str]:
    """Required keys, no extra keys, JSON types (booleans are not numbers)."""
    if not isinstance(args, dict):
        return ["arguments must be a JSON object"]
    errors = [f"missing argument '{k}'" for k in tool.params if k not in args]
    errors += [f"unexpected argument '{k}'" for k in args if k not in tool.params]
    for k, t in tool.params.items():
        v = args.get(k)
        if k in args and (isinstance(v, bool) or not isinstance(v, _TYPES[t])):
            errors.append(f"'{k}' must be {t}, got {v!r}")
    return errors


ORDERS = {1001: 40.00, 1002: 25.50, 1003: 112.80, 1004: 7.25}     # order id -> total in USD (fictional)
USD_PER_UNIT = {"USD": 1.00, "EUR": 1.10, "GBP": 1.25}              # fixed demo rates, not real ones


def lookup_order(order_id: int) -> str:
    if order_id not in ORDERS:
        raise ValueError(f"no order with id {order_id}")
    return f"Order {order_id}: total {ORDERS[order_id]:.2f} USD, status shipped."


def convert_currency(amount: float, source: str, target: str) -> str:
    if source not in USD_PER_UNIT or target not in USD_PER_UNIT:
        raise ValueError("currency must be one of USD, EUR, GBP")
    return f"{amount:.2f} {source} = {amount * USD_PER_UNIT[source] / USD_PER_UNIT[target]:.2f} {target}"


def calculate(expression: str) -> str:
    if not re.fullmatch(r"[\d\s.+\-*/()]+", expression):
        raise ValueError("only numbers, + - * / and parentheses are allowed")
    return f"{eval(expression, {'__builtins__': {}}):g}"     # safe: the regex admits arithmetic only


def make_tools() -> list[AgentTool]:
    return [
        AgentTool("lookup_order", "Get the total (in USD) and status of an order.", {"order_id": "integer"},
                  lookup_order),
        AgentTool("convert_currency", "Convert money between USD, EUR and GBP.",
                  {"amount": "number", "source": "string", "target": "string"}, convert_currency),
        AgentTool("calculate", "Evaluate an arithmetic expression.", {"expression": "string"}, calculate),
    ]


def flaky(fn: Callable[..., Any], failures: int) -> Callable[..., Any]:
    """Wrap fn so that its first `failures` calls raise TransientToolError."""
    state = {"left": failures}

    def wrapped(**kwargs):
        if state["left"] > 0:
            state["left"] -= 1
            raise TransientToolError("service temporarily unavailable")
        return fn(**kwargs)
    return wrapped


# ------------------------------------------------------------- the ReAct format

class FormatError(ValueError):
    pass


@dataclass
class Step:
    thought: str
    action: str | None = None
    action_input: dict | None = None
    final_answer: str | None = None


FIELD = re.compile(r"^(Thought|Action Input|Action|Final Answer):[ \t]*(.*?)(?=^(?:Thought|Action Input|Action|Final Answer):|\Z)",
                   re.S | re.M)


def parse_reply(text: str) -> Step:
    """Parse 'Thought: ... Action: ... Action Input: {...}' or 'Thought: ... Final Answer: ...'."""
    fields = {name: value.strip() for name, value in FIELD.findall(text)}
    thought = fields.get("Thought", "")
    if "Final Answer" in fields:
        return Step(thought, final_answer=fields["Final Answer"])
    if "Action" not in fields:
        raise FormatError("no 'Action:' or 'Final Answer:' line")
    if "Action Input" not in fields:
        raise FormatError("'Action:' must be followed by an 'Action Input:' line with a JSON object")
    try:
        args = json.loads(fields["Action Input"])
    except json.JSONDecodeError as e:
        raise FormatError(f"Action Input is not valid JSON ({e.msg})") from None
    return Step(thought, action=fields["Action"], action_input=args)


def system_prompt(tools: list[AgentTool]) -> str:
    return ("You answer questions about shop orders. You can use these tools:\n"
            + "\n".join(t.render() for t in tools)
            + "\n\nUse this format:\nThought: what to do next and why\nAction: one tool name\n"
              "Action Input: a JSON object with the arguments\n"
              "You will then get an Observation. Repeat as needed. When you know the answer, write:\n"
              "Thought: why you are done\nFinal Answer: the answer for the user")


# ------------------------------------------------------------- the loop

@dataclass
class AgentResult:
    answer: str | None
    stop_reason: str              # final_answer | max_steps | repeated_action | format_errors | token_budget
    trace: list[dict]
    messages: list[Message]

    @property
    def input_tokens(self) -> int:
        return sum(s["input_tokens"] for s in self.trace)

    @property
    def output_tokens(self) -> int:
        return sum(s["output_tokens"] for s in self.trace)


def execute(tools: dict[str, AgentTool], name: str, args: Any, retries: int, backoff_s: float,
            sleep: Callable[[float], None]) -> tuple[str, bool, int]:
    """Run one action. Returns (observation, is_error, retries used). Never raises."""
    tool = tools.get(name)
    if tool is None:
        return f"Error: unknown tool '{name}'. Available: {', '.join(tools)}", True, 0
    errors = check_args(tool, args)
    if errors:
        return "Error: " + "; ".join(errors), True, 0
    for attempt in range(retries + 1):
        try:
            return str(tool.fn(**args)), False, attempt
        except TransientToolError as e:
            if attempt == retries:
                return f"Error: {e} (gave up after {retries + 1} attempts)", True, attempt
            sleep(backoff_s * 2 ** attempt)          # exponential backoff: 0.5 s, 1 s, 2 s, ...
        except Exception as e:                      # a permanent error: report it, do not retry
            return f"Error: {e}", True, attempt
    raise AssertionError("unreachable")


def run_agent(model: Callable[[list[Message]], str], task: str, tools: list[AgentTool],
              max_steps: int = 8, repeat_limit: int | None = 2, max_format_errors: int = 2,
              retries: int = 2, backoff_s: float = 0.5, max_observation_chars: int = 300,
              max_total_tokens: int | None = None,
              sleep: Callable[[float], None] = lambda s: None) -> AgentResult:
    """Run the ReAct loop until a final answer or a guard stops it.

    repeat_limit: stop when the same (action, arguments) pair is requested more
    than this many times (None disables the check). max_total_tokens: stop before
    a model call when the tokens used so far plus the next prompt would pass this
    budget. Every step is recorded in the trace with its token counts.
    """
    registry = {t.name: t for t in tools}
    messages = [{"role": "system", "content": system_prompt(tools)}, {"role": "user", "content": task}]
    trace: list[dict] = []
    seen: Counter = Counter()
    format_errors = 0
    spent = 0
    for step in range(1, max_steps + 1):
        input_tokens = sum(estimate_tokens(m["content"]) for m in messages)
        if max_total_tokens is not None and spent + input_tokens > max_total_tokens:
            return AgentResult(None, "token_budget", trace, messages)
        reply = model(messages)
        messages.append({"role": "assistant", "content": reply})
        record = {"step": step, "input_tokens": input_tokens, "output_tokens": estimate_tokens(reply)}
        trace.append(record)
        spent += record["input_tokens"] + record["output_tokens"]
        try:
            parsed = parse_reply(reply)
        except FormatError as e:
            format_errors += 1
            record.update(kind="format_error", observation=str(e))
            if format_errors > max_format_errors:
                return AgentResult(None, "format_errors", trace, messages)
            messages.append({"role": "user", "content": f"Observation: Format error: {e}. "
                             "Reply with Thought, Action and Action Input, or with Final Answer."})
            continue
        record["thought"] = parsed.thought
        if parsed.final_answer is not None:
            record.update(kind="final", answer=parsed.final_answer)
            return AgentResult(parsed.final_answer, "final_answer", trace, messages)
        key = (parsed.action, json.dumps(parsed.action_input, sort_keys=True))
        seen[key] += 1
        tool = registry.get(parsed.action)
        record.update(kind="tool", tool=parsed.action, args=parsed.action_input,
                      valid_args=tool is None or not check_args(tool, parsed.action_input))
        if repeat_limit is not None and seen[key] > repeat_limit:
            record["observation"] = "stopped: repeated action"
            return AgentResult(None, "repeated_action", trace, messages)
        obs, is_error, used = execute(registry, parsed.action, parsed.action_input, retries, backoff_s, sleep)
        if len(obs) > max_observation_chars:
            obs = obs[:max_observation_chars] + " ...[truncated]"
        record.update(observation=obs, is_error=is_error, retries=used)
        messages.append({"role": "user", "content": f"Observation: {obs}"})
    return AgentResult(None, "max_steps", trace, messages)


def to_eval_trace(result: AgentResult, success: bool) -> dict:
    """The trace shape that chapter 13.13's trajectory metrics read; cost is in tokens."""
    steps = [{"tool": s["tool"], "valid_args": s["valid_args"]} for s in result.trace if s.get("kind") == "tool"]
    return {"success": success, "steps": steps, "cost": result.input_tokens + result.output_tokens}


# ------------------------------------------------------------- the fake model

ORDER_ID = re.compile(r"\b(\d{4})\b")
OBS_TOTAL = re.compile(r"Order (\d+): total ([\d.]+) USD")
OBS_CONVERTED = re.compile(r"= ([\d.]+) ([A-Z]{3})$")


def _history(messages: list[Message]) -> list[tuple[Step, str]]:
    """(parsed action, observation) pairs from the transcript; malformed replies are skipped."""
    pairs = []
    for i in range(2, len(messages) - 1):
        if messages[i]["role"] == "assistant" and messages[i + 1]["content"].startswith("Observation: "):
            try:
                step = parse_reply(messages[i]["content"])
            except FormatError:
                continue
            pairs.append((step, messages[i + 1]["content"].removeprefix("Observation: ")))
    return pairs


def _act(thought: str, action: str, args: dict) -> str:
    return f"Thought: {thought}\nAction: {action}\nAction Input: {json.dumps(args)}"


@dataclass
class FakeAgentModel:
    """Deterministic stand-in for an LLM that answers 'total of orders ... in CUR' tasks.

    sloppy_first: the first reply forgets the 'Action Input:' line.
    stubborn: after a failed lookup it calls the same lookup again instead of giving up.
    """

    sloppy_first: bool = False
    stubborn: bool = False
    calls: int = 0

    def __call__(self, messages: list[Message]) -> str:
        self.calls += 1
        task = messages[1]["content"]
        ids = [int(x) for x in ORDER_ID.findall(task)]
        currency = next((c for c in ("EUR", "GBP") if c in task.upper()), "USD")
        if self.sloppy_first and not any(m["role"] == "assistant" for m in messages):
            return f"Thought: I will look up order {ids[0]}.\nAction: lookup_order({ids[0]})"
        totals, failed, sum_obs, converted = {}, {}, None, None
        for step, obs in _history(messages):
            if step.action == "lookup_order":
                oid = step.action_input.get("order_id")
                m = OBS_TOTAL.match(obs)
                if m:
                    totals[oid] = float(m.group(2))
                else:
                    failed[oid] = obs
            elif step.action == "calculate" and not obs.startswith("Error"):
                sum_obs = float(obs)
            elif step.action == "convert_currency" and OBS_CONVERTED.search(obs):
                converted = OBS_CONVERTED.search(obs).group(1)
        for oid in ids:
            if oid in totals:
                continue
            if oid in failed and not self.stubborn:
                return (f"Thought: The lookup of order {oid} failed, so I cannot compute the total.\n"
                        f"Final Answer: I could not find order {oid} ({failed[oid]}), so I cannot give the total.")
            thought = f"I need the total of order {oid}." if oid not in failed else f"Let me try order {oid} again."
            return _act(thought, "lookup_order", {"order_id": oid})
        if len(ids) > 1 and sum_obs is None:
            expr = " + ".join(f"{totals[i]:.2f}" for i in ids)
            return _act("I have every total; now I add them.", "calculate", {"expression": expr})
        usd = sum_obs if len(ids) > 1 else totals[ids[0]]
        if currency != "USD" and converted is None:
            return _act(f"The total is {usd:.2f} USD; the user wants {currency}.", "convert_currency",
                        {"amount": usd, "source": "USD", "target": currency})
        value = converted if converted is not None else f"{usd:.2f}"
        return f"Thought: I have the answer.\nFinal Answer: The total is {value} {currency}."


# ------------------------------------------------------------- a small task set

TASKS = [
    ("What is the total of order 1003 in USD?", "112.80 USD"),
    ("What is the total of order 1002 in GBP?", "20.40 GBP"),
    ("What is the total of orders 1001 and 1002 in EUR?", "59.55 EUR"),
    ("What is the total of orders 1001 and 1003 in USD?", "152.80 USD"),
    ("What is the total of orders 1001, 1002 and 1004 in GBP?", "58.20 GBP"),
    ("What is the total of orders 1003 and 1009 in USD?", "could not find order 1009"),
]


def format_trace(result: AgentResult) -> str:
    """One line per step: number, kind, what was asked, what came back, tokens in/out."""
    lines = []
    for s in result.trace:
        if s["kind"] == "tool":
            what = f'{s["tool"]}({json.dumps(s["args"])}) -> {s.get("observation", "")}'
        elif s["kind"] == "final":
            what = f'FINAL {s["answer"]}'
        else:
            what = f'FORMAT ERROR {s["observation"]}'
        lines.append(f'{s["step"]:>2} {s["input_tokens"]:>4}/{s["output_tokens"]:<3} {what}')
    return "\n".join(lines)


def is_success(result: AgentResult, gold: str) -> bool:
    return result.answer is not None and gold in result.answer

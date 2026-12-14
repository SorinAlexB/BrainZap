"""Plans as programs for chapter 13.7: a small plan language (call, seq, parallel, if, for_each), a validator that rejects a
bad plan before any tool runs, an executor, and a translator from a high-level natural-language plan to tool calls."""
from __future__ import annotations

import re
from typing import Any

from agent_loop import AgentTool, check_args, execute, make_tools

# ---------------------------------------------------------------- the language
# call:     {"type": "call", "tool": name, "args": {...}, "save": var, "extract": regex, "append": listvar}
# seq:      {"type": "seq", "steps": [...]}
# parallel: {"type": "parallel", "steps": [...]}                  (branches share nothing until they finish)
# if:       {"type": "if", "cond": {"var": v, "contains": text} | {"const": bool}, "then": [...], "else": [...]}
# for_each: {"type": "for_each", "over": [literal list], "as": var, "body": [...]}
# Argument values may be literals, {"$ref": v} (a saved value), {"$num": v} (a saved value as a number) or
# {"$join": {"var": list_var, "sep": " + "}} (the items of a saved list joined with a separator).

MAX_LOOP = 10


def call(tool: str, args: dict, save: str | None = None, extract: str | None = None, append: str | None = None) -> dict:
    node = {"type": "call", "tool": tool, "args": args}
    if save: node["save"] = save
    if extract: node["extract"] = extract
    if append: node["append"] = append
    return node


def is_expr(v: Any) -> bool:
    return isinstance(v, dict) and any(k in v for k in ("$ref", "$num", "$join"))


def expr_vars(v: dict) -> list[str]:
    if "$ref" in v: return [v["$ref"]]
    if "$num" in v: return [v["$num"]]
    return [v["$join"]["var"]]


def resolve(v: Any, env: dict) -> Any:
    if not is_expr(v):
        return v
    if "$ref" in v: return env[v["$ref"]]
    if "$num" in v: return float(env[v["$num"]])
    return v["$join"]["sep"].join(str(x) for x in env[v["$join"]["var"]])


# ---------------------------------------------------------------- validation

def count_calls(node: dict) -> int:
    t = node["type"]
    if t == "call": return 1
    if t in ("seq", "parallel"): return sum(count_calls(s) for s in node["steps"])
    if t == "if": return max(sum(count_calls(s) for s in node.get("then", [])), sum(count_calls(s) for s in node.get("else", [])))
    if t == "for_each": return len(node["over"]) * sum(count_calls(s) for s in node["body"])
    return 0


def validate(plan: dict, tools: list[AgentTool], max_calls: int = 12) -> list[str]:
    """Every problem that can be found without running anything: unknown tool, bad arguments, undefined variables, a loop
    over too many items, a branch that can never run, and a plan with more tool calls than the budget."""
    reg = {t.name: t for t in tools}
    errors: list[str] = []

    def walk(node: dict, defined: set[str], path: str) -> set[str]:
        t = node.get("type")
        if t == "call":
            tool = reg.get(node["tool"])
            if tool is None:
                errors.append(f"{path}: unknown tool '{node['tool']}'")
                return defined | ({node["save"]} if node.get("save") else set())
            args = node["args"]
            lit = {k: v for k, v in args.items() if not is_expr(v)}
            sub = AgentTool(tool.name, tool.description, {k: t2 for k, t2 in tool.params.items() if k in lit}, tool.fn)
            errors.extend(f"{path}: {e}" for e in check_args(sub, lit) if not e.startswith("missing"))
            errors.extend(f"{path}: missing argument '{k}'" for k in tool.params if k not in args)
            errors.extend(f"{path}: unexpected argument '{k}'" for k in args if k not in tool.params)
            for v in args.values():
                if is_expr(v):
                    errors.extend(f"{path}: variable '{x}' is used before it is set" for x in expr_vars(v) if x not in defined)
            out = set(defined)
            for key in ("save", "append"):
                if node.get(key): out.add(node[key])
            return out
        if t == "seq":
            cur = set(defined)
            for i, s in enumerate(node["steps"]):
                cur = walk(s, cur, f"{path}.steps[{i}]")
            return cur
        if t == "parallel":
            merged = set(defined)
            for i, s in enumerate(node["steps"]):
                merged |= walk(s, set(defined), f"{path}.steps[{i}]")      # a branch cannot see another branch's variables
            return merged
        if t == "if":
            cond = node["cond"]
            if "const" in cond:
                errors.append(f"{path}: the condition is constant, so the '{'else' if cond['const'] else 'then'}' branch is unreachable")
            elif cond["var"] not in defined:
                errors.append(f"{path}: variable '{cond['var']}' is used before it is set")
            outs = []
            for branch in ("then", "else"):
                cur = set(defined)
                for i, s in enumerate(node.get(branch, [])):
                    cur = walk(s, cur, f"{path}.{branch}[{i}]")
                outs.append(cur)
            return outs[0] & outs[1]                                          # only what both branches set is certain
        if t == "for_each":
            if len(node["over"]) > MAX_LOOP:
                errors.append(f"{path}: loop over {len(node['over'])} items exceeds the bound of {MAX_LOOP}")
            cur = set(defined) | {node["as"]}
            for i, s in enumerate(node["body"]):
                cur = walk(s, cur, f"{path}.body[{i}]")
            return defined | (cur - {node["as"]})
        errors.append(f"{path}: unknown node type {t!r}")
        return defined

    walk(plan, set(), "plan")
    n = count_calls(plan)
    if n > max_calls:
        errors.append(f"plan makes {n} tool calls, over the budget of {max_calls}")
    return errors


# ---------------------------------------------------------------- execution

class PlanRun:
    def __init__(self) -> None:
        self.env: dict[str, Any] = {}
        self.log: list[str] = []
        self.time = 0.0                       # simulated: every tool call takes 1 unit


def run_plan(plan: dict, tools: list[AgentTool], max_loop: int = MAX_LOOP) -> PlanRun:
    reg = {t.name: t for t in tools}
    run = PlanRun()

    def go(node: dict, env: dict) -> float:
        """Execute `node` with `env` (mutated in place); return the simulated time it took."""
        t = node["type"]
        if t == "call":
            args = {k: resolve(v, env) for k, v in node["args"].items()}
            obs, is_error, _ = execute(reg, node["tool"], args, 0, 0.0, lambda s: None)
            run.log.append(f"{node['tool']}({args}) -> {obs}")
            if is_error:
                env["__error__"] = obs
            val = obs
            if node.get("extract") and not is_error:
                m = re.search(node["extract"], obs)
                val = m.group(1) if m else obs
            if node.get("save"): env[node["save"]] = val
            if node.get("append"): env.setdefault(node["append"], []).append(val)
            return 1.0
        if t == "seq":
            return sum(go(s, env) for s in node["steps"])
        if t == "parallel":
            base = {k: len(v) for k, v in env.items() if isinstance(v, list)}
            branch_envs, times = [], []
            for s in node["steps"]:
                e = {k: (list(v) if isinstance(v, list) else v) for k, v in env.items()}   # each branch starts from the same state
                times.append(go(s, e)); branch_envs.append(e)
            for e in branch_envs:                               # merge in the order written: a later branch wins a conflict
                for k, v in e.items():
                    if isinstance(v, list):
                        env[k] = env.get(k, []) + v[base.get(k, 0):]       # lists: add what the branch appended
                    elif env.get(k) != v:
                        env[k] = v
            return max(times, default=0.0)
        if t == "if":
            c = node["cond"]
            taken = c["const"] if "const" in c else c["contains"] in str(env.get(c["var"], ""))
            return sum(go(s, env) for s in node.get("then" if taken else "else", []))
        if t == "for_each":
            total = 0.0
            for item in node["over"][:max_loop]:                # the bound holds even if validation was skipped
                env[node["as"]] = item
                total += sum(go(s, env) for s in node["body"])
            return total
        raise ValueError(t)

    run.time = go(plan, run.env)
    return run


# ---------------------------------------------------------------- hierarchical planning

def high_level_plan(task: str) -> list[str]:
    """A stand-in for a model that writes a plan in plain language. For the task 'check the weather first' it invents a step
    that no tool can do, as a real model sometimes does."""
    ids = re.findall(r"\b(\d{4})\b", task)
    cur = next((c for c in ("EUR", "GBP") if c in task.upper()), "USD")
    steps = [f"look up the total of each order: {', '.join(ids)}", "add the totals"]
    if "weather" in task.lower():
        steps.insert(0, "check the weather in the customer's city")
    if cur != "USD":
        steps.append(f"convert the sum to {cur}")
    return steps


def translate(steps: list[str]) -> dict:
    """Map each natural-language step to tool calls. A step it does not understand becomes a call to an unknown tool, which
    the validator will reject."""
    nodes: list[dict] = []
    for s in steps:
        low = s.lower()
        if low.startswith("look up"):
            ids = [int(x) for x in re.findall(r"\b(\d{4})\b", s)]
            nodes.append({"type": "for_each", "over": ids, "as": "oid",
                          "body": [call("lookup_order", {"order_id": {"$ref": "oid"}}, extract=r"total ([\d.]+)", append="totals")]})
        elif low.startswith("add"):
            nodes.append(call("calculate", {"expression": {"$join": {"var": "totals", "sep": " + "}}}, save="usd"))
        elif low.startswith("convert"):
            cur = re.search(r"\b(EUR|GBP)\b", s).group(1)
            nodes.append(call("convert_currency", {"amount": {"$num": "usd"}, "source": "USD", "target": cur}, save="answer"))
        else:
            nodes.append(call("weather_lookup", {"city": "?"}))
    return {"type": "seq", "steps": nodes}


def critical_path(node: dict) -> float:
    """Simulated time of a plan if every call takes 1 unit: sequential parts add, parallel branches take the longest."""
    t = node["type"]
    if t == "call": return 1.0
    if t == "seq": return sum(critical_path(s) for s in node["steps"])
    if t == "parallel": return max((critical_path(s) for s in node["steps"]), default=0.0)
    if t == "if": return max(sum(critical_path(s) for s in node.get("then", [])), sum(critical_path(s) for s in node.get("else", [])))
    return min(len(node["over"]), MAX_LOOP) * sum(critical_path(s) for s in node["body"])

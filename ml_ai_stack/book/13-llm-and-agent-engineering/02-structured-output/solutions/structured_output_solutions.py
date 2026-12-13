"""Reference solutions for the chapter 13.2 exercises.

Exercise 4 (written part). Replacing every ' with " breaks any string that
contains an apostrophe, such as "O'Brien": the result has an unbalanced quote
and no longer parses, or worse, parses into different text. A local fix is
safe only when you can show it does not change any value; otherwise send the
error back to the model.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from structured_output import END, extract_json, generate_structured, validate


def extract_all_json(text: str) -> list:
    """Every top-level JSON object or array in `text`, parsed, in order.

    Candidates that are balanced but not valid JSON are skipped.
    """
    out, pos = [], 0
    while True:
        starts = [i for i in (text.find("{", pos), text.find("[", pos)) if i != -1]
        if not starts:
            return out
        start = min(starts)
        try:
            chunk = extract_json(text[start:])
        except ValueError:
            return out
        try:
            out.append(json.loads(chunk))
            pos = start + len(chunk)
        except json.JSONDecodeError:
            pos = start + 1


INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string", "minLength": 1},
        "currency": {"enum": ["EUR", "USD", "GBP"]},
        "total": {"type": "number", "minimum": 0},
        "lines": {
            "type": "array", "minItems": 1,
            "items": {
                "type": "object",
                "properties": {"description": {"type": "string"}, "amount": {"type": "number"}},
                "required": ["description", "amount"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["vendor", "currency", "total", "lines"],
    "additionalProperties": False,
}


def cheap_fix(text: str) -> str:
    """Repair two common syntax slips without a model call.

    Removes a comma right before } or ], and, only if the text contains no
    double quote at all, turns single quotes into double quotes.
    """
    fixed = re.sub(r",\s*([}\]])", r"\1", text)
    if '"' not in fixed:
        fixed = fixed.replace("'", '"')
    return fixed


def attempts_curve(model, emails, make_messages, schema, max_k: int = 4) -> list[tuple[int, int, float]]:
    """For each attempt cap k = 1..max_k: (k, number valid, mean calls per email)."""
    rows = []
    for k in range(1, max_k + 1):
        results = [generate_structured(model, make_messages(e), schema, max_attempts=k) for e, *_ in emails]
        rows.append((k, sum(r.ok for r in results), sum(r.attempts for r in results) / len(results)))
    return rows


def constrained_greedy_tokens(scores: Callable[[str], dict[str, float]], allowed: list[str],
                              vocab: list[str], max_steps: int = 100) -> str:
    """Greedy decoding over multi-character tokens, restricted to `allowed` outputs.

    A token t is allowed after prefix p when p + t is a prefix of some allowed
    string. END is allowed when p itself is an allowed string. `scores(p)` gives
    a score per token (and END); missing tokens score minus infinity.
    """
    out = ""
    for _ in range(max_steps):
        valid = [t for t in vocab if any(s.startswith(out + t) for s in allowed)]
        if out in allowed:
            valid.append(END)
        if not valid:
            raise ValueError("no allowed continuation")
        sc = scores(out)
        best = max(valid, key=lambda t: sc.get(t, float("-inf")))
        if best == END:
            return out
        out += best
    raise ValueError("max_steps reached")


def is_valid(instance, schema) -> bool:
    """Convenience wrapper used in the tests."""
    return not validate(instance, schema)

"""Structured output from scratch for chapter 13.2.

- `extract_json`: pull the first JSON value out of a chatty reply.
- `validate`: a small JSON Schema validator (a subset of draft 2020-12).
- `generate_structured`: call a model, validate, feed errors back, retry.
- `constrained_greedy`: decoding that can only produce strings from an allowed set.
- `FakeJSONModel`: a deterministic STAND-IN for a chat LLM that makes the
  format mistakes real models make, and fixes a mistake once feedback names it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

Message = dict[str, str]

# ---------------------------------------------------------------- extraction

FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)


def extract_json(text: str) -> str:
    """Return the first complete JSON object or array in `text`.

    Looks inside a ``` code fence first. Scans brackets while skipping over
    string literals, so braces inside strings do not count. Raises ValueError
    if no balanced object or array is found.
    """
    m = FENCE.search(text)
    if m:
        text = m.group(1)
    start = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
    if start == -1:
        raise ValueError("no JSON object or array found")
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise ValueError("unbalanced brackets: the JSON value is cut off")


# ---------------------------------------------------------------- validation

def _type_ok(value: Any, t: str) -> bool:
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    if t == "string":
        return isinstance(value, str)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "null":
        return value is None
    if isinstance(value, bool):          # True is an int in Python, not a number in JSON
        return False
    if t == "integer":
        return isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    if t == "number":
        return isinstance(value, (int, float))
    raise ValueError(f"unknown type {t!r}")


def _json_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    return {dict: "object", list: "array", str: "string", int: "integer",
            float: "number"}.get(type(value), type(value).__name__)


def validate(instance: Any, schema: dict, path: str = "$") -> list[str]:
    """Return a list of error messages; an empty list means valid.

    Supported keywords: type, enum, const, properties, required,
    additionalProperties, items, minItems, maxItems, minLength, maxLength,
    pattern, minimum, maximum, exclusiveMinimum, exclusiveMaximum.
    Paths use $ for the root, $.key for object members and $[i] for array items.
    """
    errors: list[str] = []
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(instance, t) for t in types):
            return [f"{path}: expected {' or '.join(types)}, got {_json_name(instance)}"]
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} is not one of {schema['enum']}")
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: must equal {schema['const']!r}")

    if isinstance(instance, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: missing required property '{key}'")
        extra = schema.get("additionalProperties", True)
        for key, val in instance.items():
            if key in props:
                errors += validate(val, props[key], f"{path}.{key}")
            elif extra is False:
                errors.append(f"{path}: unexpected property '{key}'")
            elif isinstance(extra, dict):
                errors += validate(val, extra, f"{path}.{key}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: needs at least {schema['minItems']} items, has {len(instance)}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: allows at most {schema['maxItems']} items, has {len(instance)}")
        if "items" in schema:
            for i, item in enumerate(instance):
                errors += validate(item, schema["items"], f"{path}[{i}]")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            errors.append(f"{path}: {instance!r} does not match pattern {schema['pattern']}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} is less than minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} is greater than maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {instance} must be greater than {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: {instance} must be less than {schema['exclusiveMaximum']}")
    return errors


# ---------------------------------------------------------------- repair loop

@dataclass
class StructuredResult:
    data: Any | None              # the parsed, valid value, or None if every attempt failed
    attempts: int
    errors: list[list[str]] = field(default_factory=list)  # errors seen at each failed attempt
    messages: list[Message] = field(default_factory=list)  # the full conversation

    @property
    def ok(self) -> bool:
        return self.data is not None


def check_reply(reply: str, schema: dict) -> tuple[Any | None, list[str]]:
    """Extract, parse and validate one reply. Returns (value or None, errors)."""
    try:
        value = json.loads(extract_json(reply))
    except (ValueError, json.JSONDecodeError) as e:   # JSONDecodeError is a ValueError
        return None, [f"not valid JSON: {e}"]
    errs = validate(value, schema)
    return (value, []) if not errs else (None, errs)


def feedback_message(errors: list[str]) -> Message:
    """The user turn that tells the model what to fix."""
    bullet = "\n".join(f"- {e}" for e in errors)
    return {"role": "user", "content": (
        "Your reply could not be used. Fix these problems and reply with only the "
        f"corrected JSON:\n{bullet}")}


def generate_structured(model: Callable[[list[Message]], str], messages: list[Message],
                        schema: dict, max_attempts: int = 3) -> StructuredResult:
    """Ask, check, and on failure append the reply plus the errors and ask again."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    convo = list(messages)
    seen: list[list[str]] = []
    for attempt in range(1, max_attempts + 1):
        reply = model(convo)
        convo.append({"role": "assistant", "content": reply})
        value, errs = check_reply(reply, schema)
        if not errs:
            return StructuredResult(value, attempt, seen, convo)
        seen.append(errs)
        if attempt < max_attempts:
            convo.append(feedback_message(errs))
    return StructuredResult(None, max_attempts, seen, convo)


# ---------------------------------------------------------------- constrained decoding

END = "<end>"


def constrained_greedy(scores: Callable[[str], dict[str, float]], allowed: list[str],
                       max_len: int = 100) -> str:
    """Greedy character-level decoding that can only emit a string from `allowed`.

    `scores(prefix)` returns a score for every next symbol (characters and END).
    At each step every symbol that would leave the set of valid prefixes is
    masked out (its score set to minus infinity) before taking the argmax.
    This is the idea behind grammar- and schema-constrained decoding.
    """
    out = ""
    for _ in range(max_len):
        valid = {s[len(out)] for s in allowed if s.startswith(out) and len(s) > len(out)}
        if out in allowed:
            valid.add(END)
        if not valid:
            raise ValueError("no allowed continuation")
        sc = scores(out)
        best = max(valid, key=lambda sym: (sc.get(sym, float("-inf")), sym == END))
        if best == END:
            return out
        out += best
    raise ValueError("max_len reached")


def unconstrained_greedy(scores: Callable[[str], dict[str, float]], max_len: int = 100) -> str:
    """Plain greedy decoding over the same scores, for comparison."""
    out = ""
    for _ in range(max_len):
        sc = scores(out)
        best = max(sc, key=sc.get)
        if best == END:
            return out
        out += best
    return out


# ---------------------------------------------------------------- the fake model and data

MEETING_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "minLength": 1},
        "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "attendees": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "priority": {"enum": ["low", "normal", "high"]},
        "duration_minutes": {"type": "integer", "minimum": 5, "maximum": 480},
    },
    "required": ["title", "date", "attendees", "priority", "duration_minutes"],
    "additionalProperties": False,
}

# Fictional emails, the correct extraction, and what the fake gets wrong first.
EMAILS = [
    ("Hi all, budget review on 2026-03-04 with Ana and Ben, 30 minutes. Fairly urgent.",
     {"title": "Budget review", "date": "2026-03-04", "attendees": ["Ana", "Ben"],
      "priority": "high", "duration_minutes": 30}, []),
    ("Quick sync with Chen on 2026-03-05 about the roadmap, 15 min, no rush.",
     {"title": "Roadmap sync", "date": "2026-03-05", "attendees": ["Chen"],
      "priority": "low", "duration_minutes": 15}, ["prose"]),
    ("Design critique 2026-03-06, Dana, Eli and Fay, one hour.",
     {"title": "Design critique", "date": "2026-03-06", "attendees": ["Dana", "Eli", "Fay"],
      "priority": "normal", "duration_minutes": 60}, ["trailing_comma"]),
    ("Hiring panel for the data role on 2026-03-09: Gus and Hana, 45 minutes, important.",
     {"title": "Hiring panel", "date": "2026-03-09", "attendees": ["Gus", "Hana"],
      "priority": "high", "duration_minutes": 45}, ["string_attendees"]),
    ("Retro on 2026-03-10 with Ivo, 30 minutes.",
     {"title": "Retro", "date": "2026-03-10", "attendees": ["Ivo"],
      "priority": "normal", "duration_minutes": 30}, ["missing_duration"]),
    ("URGENT: incident review 2026-03-11 with Jun and Kai, 90 minutes.",
     {"title": "Incident review", "date": "2026-03-11", "attendees": ["Jun", "Kai"],
      "priority": "high", "duration_minutes": 90}, ["bad_enum"]),
    ("Vendor call 2026-03-12 with Lea, 20 minutes, low priority.",
     {"title": "Vendor call", "date": "2026-03-12", "attendees": ["Lea"],
      "priority": "low", "duration_minutes": 20}, ["single_quotes", "duration_string"]),
    ("Offsite planning 2026-03-13 in Room 4 with Max and Noa, 2 hours.",
     {"title": "Offsite planning", "date": "2026-03-13", "attendees": ["Max", "Noa"],
      "priority": "normal", "duration_minutes": 120}, ["extra_field"]),
    ("1:1 with Omar next Friday, 30 minutes.",
     {"title": "1:1", "date": "2026-03-20", "attendees": ["Omar"],
      "priority": "normal", "duration_minutes": 30}, ["stubborn_date"]),
    ("Board prep on 2026-03-16 with Pia and Quinn, 60 minutes, high priority.",
     {"title": "Board prep", "date": "2026-03-16", "attendees": ["Pia", "Quinn"],
      "priority": "high", "duration_minutes": 60}, ["wrong_date"]),
    ("Lunch and learn 2026-03-17, everyone welcome: Ravi, Sara, Tom, 50 minutes.",
     {"title": "Lunch and learn", "date": "2026-03-17", "attendees": ["Ravi", "Sara", "Tom"],
      "priority": "low", "duration_minutes": 50}, ["prose", "string_attendees"]),
    ("Security training 2026-03-18 for Uma, 40 minutes.",
     {"title": "Security training", "date": "2026-03-18", "attendees": ["Uma"],
      "priority": "normal", "duration_minutes": 40}, []),
]

# Which feedback text makes the fake fix which defect. "wrong_date" and
# "stubborn_date" are never fixed: one is not detectable, one the model cannot do.
FIXED_BY = {
    "trailing_comma": "not valid JSON", "single_quotes": "not valid JSON",
    "string_attendees": "$.attendees", "missing_duration": "'duration_minutes'",
    "bad_enum": "$.priority", "duration_string": "$.duration_minutes",
    "extra_field": "unexpected property",
}


@dataclass
class FakeJSONModel:
    """Deterministic stand-in for a chat LLM asked to extract a meeting as JSON.

    It finds which email the conversation is about and starts from the correct
    extraction (it is a competent model), then renders it with that email's
    format defects. A defect disappears once a user turn quotes its error.
    """

    calls: int = 0

    def __call__(self, messages: list[Message]) -> str:
        self.calls += 1
        convo = "\n".join(m["content"] for m in messages if m["role"] in ("system", "user"))
        for email, gold, defects in EMAILS:
            if email in convo:
                break
        else:
            return "I could not find a meeting in your message."
        first_reply = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), len(messages))
        feedback = "\n".join(m["content"] for m in messages[first_reply:] if m["role"] == "user")
        active = [d for d in defects if d not in FIXED_BY or FIXED_BY[d] not in feedback]
        return self._render(dict(gold), active)

    @staticmethod
    def _render(data: dict, defects: list[str]) -> str:
        if "string_attendees" in defects:
            data["attendees"] = ", ".join(data["attendees"])
        if "missing_duration" in defects:
            del data["duration_minutes"]
        if "bad_enum" in defects:
            data["priority"] = "urgent"
        if "duration_string" in defects:
            data["duration_minutes"] = str(data["duration_minutes"])
        if "extra_field" in defects:
            data["location"] = "Room 4"
        if "stubborn_date" in defects:
            data["date"] = "next Friday"
        if "wrong_date" in defects:
            data["date"] = "2026-03-15"          # well-formed, plausible, wrong
        text = json.dumps(data)
        if "trailing_comma" in defects:
            text = text[:-1] + ",}"
        if "single_quotes" in defects:
            text = text.replace('"', "'")
        if "prose" in defects:
            text = f"Sure! Here is the meeting as JSON:\n```json\n{text}\n```\nAnything else?"
        return text


SYSTEM_PROMPT = (
    "Extract the meeting from the email. Reply with only a JSON object with keys "
    "title (string), date (YYYY-MM-DD), attendees (array of names), priority "
    "(low, normal or high) and duration_minutes (integer)."
)


def meeting_messages(email: str) -> list[Message]:
    """The first request for one email."""
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"<email>{email}</email>"}]

# 13.2 Structured output

> Track: **Core** · Time: ~75 min · Prerequisites: [13.1 Prompting](../01-prompting/README.md), [12.11 Decoding and sampling](../../12-llms/11-decoding-and-sampling/README.md), [0.5 Functions, classes, and modules](../../00-start-here/05-python-functions-classes-modules/README.md)
>
> You will be able to: get machine-readable JSON out of a model by combining a schema, a validator you wrote yourself, and a repair loop that feeds errors back; explain how constrained decoding guarantees the format; and measure validity and correctness separately.

**Origin.** JSON was specified by Douglas Crockford in the early 2000s and first standardised in 2006 as RFC 4627, and the current standard is RFC 8259 ([Bray 2017](#references)). JSON Schema, a JSON vocabulary for describing what a valid document looks like, has been developed as a series of drafts since 2009; the current one is draft 2020-12 ([JSON Schema 2022](#references)). Constraining an LLM's sampling so that it can only emit text matching a regular expression or grammar was made efficient by indexing the grammar against the token vocabulary ([Willard and Louf 2023](#references)).

## Why this matters

The ticket router from chapter 13.1 needed one word. Most applications need more: an invoice parser needs a vendor, a date, line items and a total; an agent needs a tool name and typed arguments. Downstream code calls `json.loads` and reads keys. If one reply in fifty has a trailing comma, a missing key or `"duration": "30"` instead of `30`, the pipeline crashes or, worse, stores garbage. You need three things: a precise description of the expected output, a check that rejects anything else, and a plan for what to do when the check fails.

## Intuition

Think of the model as a new colleague filling in a form. You hand them the blank form (the schema), you check every form they return (validation), and when something is wrong you hand it back with a note saying exactly which box is wrong (repair). A form with every box filled in correctly can still contain a wrong date, so you also spot-check the content against known answers (evaluation).

```mermaid
flowchart LR
  P[Prompt + schema] --> M[Model]
  M --> X[Extract JSON from reply]
  X -->|parse error| F[Feedback: what is wrong]
  X --> V[Validate against schema]
  V -->|errors| F
  F --> M
  V -->|valid| D[Use the data]
```

There are four levels of help, from weakest to strongest:

| Level | How | Guarantees |
| --- | --- | --- |
| Instructions + examples | Describe the format in the prompt, show one example | Nothing |
| Validate + repair | Parse and validate every reply, retry with the errors | Valid output or a clean failure, at the cost of extra calls |
| JSON mode | The provider constrains decoding to syntactically valid JSON | Parseable, but keys and types can still be wrong |
| Schema-constrained decoding | Decoding is constrained to the schema itself | Valid against the schema (for the schema features supported) |

All four guarantee nothing about whether the values are true.

## The idea, precisely

**JSON values.** A JSON value is an object (`{"key": value, ...}` with string keys), an array (`[value, ...]`), a string in double quotes, a number, `true`, `false` or `null`. Single quotes, trailing commas and comments are not JSON.

**A schema is a predicate.** A JSON Schema S defines the set of valid documents; validation computes whether a document d is in that set. A schema is itself a JSON object of keywords, each a constraint that applies when the document has the right shape:

| Keyword | Applies to | Constraint |
| --- | --- | --- |
| `type` | any | one of object, array, string, integer, number, boolean, null (or a list of these) |
| `enum`, `const` | any | value is one of a list / equals one value |
| `properties`, `required`, `additionalProperties` | object | schema per key, keys that must exist, what to do with other keys |
| `items`, `minItems`, `maxItems` | array | schema for each item, length bounds |
| `minLength`, `maxLength`, `pattern` | string | length bounds, a regular expression the string must contain a match for |
| `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` | number | numeric bounds |

Two details trip up hand-written validators. In JSON Schema `true` is a boolean and not an integer, but in Python `isinstance(True, int)` is `True`. And `1.0` counts as an integer, because JSON Schema defines an integer as any number whose fractional part is zero.

**Validation is recursive.** valid(d, S) holds when every keyword of S holds at the top, and for each property, item or nested schema, the same check holds one level down. Writing it as a recursive function that carries a path (`$.attendees[2]`) gives error messages that point at the exact box on the form.

**The repair loop.** Let a = the number of attempts allowed. Attempt t sends the conversation so far, receives reply rₜ, and checks it. If it fails, append rₜ as an assistant turn and a user turn listing the errors, then try again. The loop ends with a valid value after t ≤ a attempts or a failure after a attempts. If a fraction q of first replies fail and each repair succeeds with probability s, the expected number of calls per item is about 1 + q + q(1−s) + ..., so cost grows with the failure rate. Measure q and s on your data.

**Constrained decoding.** At each step the model produces a score for every token in its vocabulary. A constraint (a regular expression, a grammar, or a JSON Schema compiled into one) defines which prefixes can still be completed into valid output. Setting the score of every token that would leave that set to −∞ before choosing makes invalid output impossible. Willard and Louf (2023) showed how to precompute, for each state of the constraint's automaton, which vocabulary tokens are allowed, so the mask costs little per step.

## Build it

The code lives in [`src/structured_output.py`](src/structured_output.py). The model is `FakeJSONModel`, a **deterministic stand-in** for a chat LLM. It knows the right extraction for each of twelve fictional emails (it is a competent model) and renders it with that email's format mistakes: chatty prose around the JSON, a trailing comma, single quotes, a string where an array belongs, a missing key, a value outside the allowed set, an extra key. Like a real model, it fixes a mistake once a feedback message names it. One mistake it cannot fix, and one it makes silently.

### Step 1: find the JSON in a chatty reply

```python
import json
from structured_output import (EMAILS, MEETING_SCHEMA, FakeJSONModel, END, check_reply,
                               constrained_greedy, extract_json, generate_structured,
                               meeting_messages, unconstrained_greedy, validate)

reply = 'Sure! Here is the meeting as JSON:\n```json\n{"title": "Roadmap {sync}", "n": [1, 2]}\n```\nAnything else?'
print(extract_json(reply))
print(extract_json('The answer is {"a": "}"} and that is all.'))
```

Expected output:

```text
{"title": "Roadmap {sync}", "n": [1, 2]}
{"a": "}"}
```

`extract_json` looks inside a code fence if there is one, then walks the text counting brackets. It tracks whether it is inside a string, so the `}` in `"}"` and the braces in `"Roadmap {sync}"` do not end the object. A regular expression such as `\{.*\}` gets both of these wrong.

### Step 2: a validator

The schema for a meeting:

```python
for key, rule in MEETING_SCHEMA["properties"].items():
    print(f"{key:17} {rule}")
print("required:", MEETING_SCHEMA["required"])
print("additionalProperties:", MEETING_SCHEMA["additionalProperties"])
```

Expected output:

```text
title             {'type': 'string', 'minLength': 1}
date              {'type': 'string', 'pattern': '^\\d{4}-\\d{2}-\\d{2}$'}
attendees         {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1}
priority          {'enum': ['low', 'normal', 'high']}
duration_minutes  {'type': 'integer', 'minimum': 5, 'maximum': 480}
required: ['title', 'date', 'attendees', 'priority', 'duration_minutes']
additionalProperties: False
```

(Python prints the backslashes of the date pattern doubled because it shows the string's repr; the pattern itself is `^\d{4}-\d{2}-\d{2}$`, four digits, dash, two digits, dash, two digits.)

`validate(instance, schema)` returns a list of error strings, empty when valid. It checks `type` first and stops at that level if the type is wrong (there is no point checking the length of something that should be an array but is a number), then the keywords for that type, then recurses into properties and items with a longer path.

```python
bad = {"title": "", "date": "4 March", "attendees": ["Ana", 7],
       "priority": "urgent", "duration_minutes": True, "room": 4}
for err in validate(bad, MEETING_SCHEMA):
    print(err)
print(validate({"title": "x", "date": "2026-03-04", "attendees": ["Ana"],
                "priority": "low", "duration_minutes": 30.0}, MEETING_SCHEMA))
```

Expected output:

```text
$.title: shorter than 1 characters
$.date: '4 March' does not match pattern ^\d{4}-\d{2}-\d{2}$
$.attendees[1]: expected string, got integer
$.priority: 'urgent' is not one of ['low', 'normal', 'high']
$.duration_minutes: expected integer, got boolean
$: unexpected property 'room'
[]
```

Every message carries the path to the offending value. `True` is rejected as an integer even though Python would accept it, and `30.0` is accepted, both as the JSON Schema specification requires.

### Step 3: one call, then the repair loop

What does the model send first for a few emails?

```python
def short(error: str) -> str:
    """Hide the parser's own wording, which differs between Python versions."""
    return "not valid JSON" if error.startswith("not valid JSON") else error


model = FakeJSONModel()
for email, gold, defects in EMAILS[2:5]:
    reply = model(meeting_messages(email))
    value, errors = check_reply(reply, MEETING_SCHEMA)
    print(defects, "->", [short(e) for e in errors])
```

Expected output:

```text
['trailing_comma'] -> ['not valid JSON']
['string_attendees'] -> ['$.attendees: expected array, got string']
['missing_duration'] -> ["$: missing required property 'duration_minutes'"]
```

(The `short` helper hides the wording of the JSON parse error, which comes from Python's `json` module and differs between Python versions; the full message is what the repair loop sends the model.) Now let the loop hand each error back to the model:

```python
result = generate_structured(model, meeting_messages(EMAILS[6][0]), MEETING_SCHEMA, max_attempts=3)
print("ok:", result.ok, "after", result.attempts, "attempts")
for turn in result.messages[2:]:
    if turn["role"] == "assistant":
        print("[assistant]", turn["content"][:60].rstrip(), "...")
    else:
        print("[user]     ", [short(line.removeprefix("- ")) for line in turn["content"].splitlines()[1:]])
```

Expected output:

```text
ok: True after 3 attempts
[assistant] {'title': 'Vendor call', 'date': '2026-03-12', 'attendees': ...
[user]      ['not valid JSON']
[assistant] {"title": "Vendor call", "date": "2026-03-12", "attendees": ...
[user]      ['$.duration_minutes: expected integer, got string']
[assistant] {"title": "Vendor call", "date": "2026-03-12", "attendees": ...
```

The first reply used single quotes, which is Python syntax, not JSON. After the parse error came back, the model fixed the quotes and exposed a second mistake, `"duration_minutes": "20"`, a string. Errors often come in layers like this: you cannot see the type error until the syntax is fixed. That is why the loop allows more than one repair.

### Step 4: measure validity and correctness

Run every email and count. Validity says whether downstream code can use the output. Correctness says whether it is right. Both matter, and only the second needs labelled answers.

```python
model = FakeJSONModel()
first_ok = repaired_ok = exact = attempts = 0
for email, gold, _ in EMAILS:
    first_ok += not check_reply(model(meeting_messages(email)), MEETING_SCHEMA)[1]
    r = generate_structured(model, meeting_messages(email), MEETING_SCHEMA, max_attempts=3)
    repaired_ok += r.ok
    exact += r.ok and r.data == gold
    attempts += r.attempts
n = len(EMAILS)
print(f"valid on first try {first_ok}/{n}, valid after repair {repaired_ok}/{n}, "
      f"exactly right {exact}/{n}, mean calls per email {attempts / n:.2f}")
```

Expected output:

```text
valid on first try 4/12, valid after repair 11/12, exactly right 10/12, mean calls per email 1.83
```

Three things to read off. The repair loop lifts validity from 4 to 11 of 12, at the price of 83% more calls. One email never becomes valid: it says "next Friday", and the model cannot turn that into a date without knowing today's date, so after three attempts the loop gives up and returns a clean failure instead of bad data. And one valid reply is wrong: the board-prep meeting came back as 2026-03-15 instead of 2026-03-16. A well-formed wrong date passes every schema. Only comparison against labelled answers catches it.

### Step 5: constrained decoding

A schema check after the fact costs a retry. Constrained decoding prevents the error during generation. Here is the idea at the character level. A toy scorer stands in for a language model that "wants" to write `Positive.`; we need one of three lowercase labels.

```python
WANT = "Positive."
VOCAB = "abcdefghijklmnopqrstuvwxyzPN."

def toy_scores(prefix):
    """Scores for the next symbol: a stand-in for a model's logits."""
    sc = {c: 0.0 for c in VOCAB}
    sc[END] = 0.0
    i = len(prefix)
    if i < len(WANT):
        sc[WANT[i].lower()] = 1.0
        sc[WANT[i]] = 2.0
    else:
        sc[END] = 2.0
    return sc

print(repr(unconstrained_greedy(toy_scores)))
print(repr(constrained_greedy(toy_scores, ["positive", "negative", "neutral"])))
```

Expected output:

```text
'Positive.'
'positive'
```

At the first step only `p` and `n` begin an allowed string, so the higher-scoring `P` is masked and the best remaining symbol, `p`, wins. After `positive` the only allowed continuation is the end, so the `.` is masked too. Real implementations do the same over the tokenizer's vocabulary (chapter [12.2](../../12-llms/02-tokenization/README.md)), with the allowed set computed from a grammar or a JSON Schema. Constraining the format leaves the model's judgement alone: if the scores had favoured `negative`, the output would have been a perfectly formatted `negative`.

## Use it

The `jsonschema` package is the standard validator in Python. It is installed with `nbformat`, which this book requires. It agrees with our validator on every reply the fake produces:

```python
import jsonschema

checker = jsonschema.Draft202012Validator(MEETING_SCHEMA)
docs = [bad]
for email, _, _ in EMAILS:
    try:
        docs.append(json.loads(extract_json(FakeJSONModel()(meeting_messages(email)))))
    except ValueError:
        pass                                      # the two replies that are not JSON at all
agree = sum((not validate(d, MEETING_SCHEMA)) == checker.is_valid(d) for d in docs)
print(f"jsonschema and our validator agree on {agree}/{len(docs)} documents")
```

Expected output:

```text
jsonschema and our validator agree on 11/11 documents
```

The tests in [`tests/`](tests/test_structured_output.py) run a larger comparison, including the `True`-versus-integer edge case.

In application code, many teams describe the schema as a typed class (for example with Pydantic) and generate the JSON Schema from it, so the same definition drives validation and the prompt.

With a real provider you can usually skip the repair loop for format errors, because the major APIs offer schema-constrained output (as of 2026). Each provider supports a subset of JSON Schema: typically every object must list all its keys in `required` and set `additionalProperties: false`, and some keywords (patterns, numeric bounds) may be unsupported or only partly enforced. Check the provider's documentation and keep your own validator anyway, as a guard against the subset it does not enforce. This code is optional and needs an API key:

```python
# no-run
import anthropic
from openai import OpenAI

strict_schema = {**MEETING_SCHEMA}          # adapt to the provider's supported subset
messages = meeting_messages(EMAILS[0][0])

# Anthropic Messages API: structured outputs via output_config (shape as of 2026).
client = anthropic.Anthropic()
reply = client.messages.create(
    model="<current-model-id>", max_tokens=1024,
    system=messages[0]["content"], messages=messages[1:],
    output_config={"format": {"type": "json_schema", "schema": strict_schema}},
)
data = json.loads(next(b.text for b in reply.content if b.type == "text"))

# OpenAI-compatible Chat Completions: response_format with a JSON schema.
client = OpenAI()
reply = client.chat.completions.create(
    model="<current-model-id>", messages=messages,
    response_format={"type": "json_schema",
                     "json_schema": {"name": "meeting", "schema": strict_schema, "strict": True}},
)
data = json.loads(reply.choices[0].message.content)
print(validate(data, MEETING_SCHEMA))      # still check; and evaluate against labels
```

Local inference servers and libraries (for example llama.cpp grammars, vLLM, Outlines) implement the same masking for open-weight models.

One design tip that follows from left-to-right generation: if the task needs reasoning, put a `reasoning` string field before the answer fields in the schema. The model then writes its reasoning before it commits to the answer, instead of justifying an answer it has already emitted.

## Common mistakes

- **Parsing with a regular expression.** `re.search(r"\{.*\}", text)` breaks on braces inside strings and on two JSON objects in one reply. Scan brackets with string awareness, or use constrained output.
- **Trusting `isinstance(x, int)`.** In Python `True` is an `int`. A validator built on `isinstance` accepts `true` for an integer field.
- **Treating valid as correct.** The schema accepted a wrong date. Measure field-level accuracy on labelled examples, not only the parse or validity rate.
- **Retrying without saying what was wrong.** Sending the same prompt again often produces the same mistake. Put the exact errors, with paths, in the feedback turn.
- **Unbounded repair loops.** Some inputs cannot be fixed (the "next Friday" email). Cap the attempts, return a clear failure, and count how often it happens.

## Summary

- Describe the output with a JSON Schema; it is a precise, checkable contract between the model and your code.
- Extract JSON with a string-aware bracket scanner, then validate recursively with error paths such as `$.attendees[1]`.
- A repair loop appends the bad reply and its errors and asks again, with a cap on attempts; errors often come in layers.
- Constrained decoding masks every token that would leave the valid set, so the format is guaranteed; it cannot make the content right.
- Report validity rate, calls per item and correctness against labels; they measure different things.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Bray, T. (Ed.) (2017). The JavaScript Object Notation (JSON) Data Interchange Format. RFC 8259, IETF. https://doi.org/10.17487/RFC8259
- JSON Schema (2022). JSON Schema: A Media Type for Describing JSON Documents, draft 2020-12, and JSON Schema Validation, draft 2020-12. https://json-schema.org/specification
- Willard, B. T., Louf, R. (2023). Efficient Guided Generation for Large Language Models. arXiv:2307.09702. https://arxiv.org/abs/2307.09702
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 2, section "Structured Outputs".
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 6, section "Output Verification".
- Python Software Foundation. `json` — JSON encoder and decoder. https://docs.python.org/3/library/json.html

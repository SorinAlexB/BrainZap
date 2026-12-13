# 13.6 Tool use and function calling

> Track: **Core** · Time: ~75 min · Prerequisites: [13.2 Structured output](../02-structured-output/README.md), [13.1 Prompting](../01-prompting/README.md)
>
> You will be able to: describe a Python function as a tool with a JSON Schema, run the model's tool calls through an executor that validates arguments and turns every failure into a message the model can act on, handle parallel calls and side effects safely, and measure how often the model picks the right tool with the right arguments.

**Origin.** Letting a language model hand sub-tasks to external modules such as a calculator or a database was proposed as the MRKL architecture ([Karpas et al. 2022](#references)). Toolformer showed that a model can learn when to insert API calls into its own text and how to use the results ([Schick et al. 2023](#references)). OpenAI added function calling to its chat API in June 2023 ([OpenAI 2023](#references)), and the other major providers followed with the same pattern: the developer describes functions with JSON Schema, the model replies with a function name and arguments, and the application runs the function.

## Why this matters

A model cannot look up order 1001, knows no exchange rate newer than its training data, and gets long multiplications wrong. Tools fix all three, and every agent in the rest of this part is built from them. They also add a new way to fail. The model can call a tool that does not exist, send `"1,200"` where a number belongs, call the refund tool when the user only asked about a refund, or trigger a function that raises an exception in the middle of a conversation. If your code trusts the call, one bad argument crashes the app or moves money. If your code checks every call and tells the model precisely what went wrong, most of these failures repair themselves in one extra round.

## Intuition

The model never runs anything. It writes a request, like a customer filling in a form at a counter. Your application is the clerk: it checks the form, does the work, and hands back a receipt. The model reads the receipt and either fills in another form or answers the user.

```mermaid
sequenceDiagram
  participant U as User
  participant A as Application
  participant M as Model
  participant T as Tool (Python function)
  U->>A: "Convert 1,200 USD to EUR"
  A->>M: messages + tool specs
  M-->>A: tool call: convert_currency {"amount": "1,200", ...}
  A->>A: validate arguments: amount must be a number
  A->>M: tool result (error): expected number, got string
  M-->>A: tool call: convert_currency {"amount": 1200.0, ...}
  A->>T: convert_currency(amount=1200.0, source="USD", target="EUR")
  T-->>A: "1200.00 USD = 1090.91 EUR"
  A->>M: tool result
  M-->>A: final text answer
  A->>U: "1200.00 USD = 1090.91 EUR"
```

Three things decide whether this goes well. The model has to choose the right tool, and all it knows about your tools is their names, descriptions and schemas. It has to fill in the arguments correctly. And your code has to survive the cases where it does not.

## The idea, precisely

**A tool** is a triple (name, description, parameters), where parameters is a JSON Schema of type `object` (chapter [13.2](../02-structured-output/README.md)), plus the function that implements it. The model is shown only the triple. It is serialised into the prompt on every request, so tool definitions cost input tokens on every call, whether or not a tool is used.

**A model reply** is either text or a list of one or more **tool calls**. A call is (id, name, arguments), where arguments is JSON text written by the model and id is a string the application must echo back with the result. Several calls in one reply are **parallel calls**: they do not depend on each other, so the application may run them in any order, or concurrently, and returns one result per id.

**A tool result** is a message with role `tool` that carries the call's id, the output as text, and an error flag. The conversation for one user turn is therefore

```text
user → assistant(calls c1..ck) → tool(c1) … tool(ck) → assistant(calls or text) → …
```

and it ends when the model replies with text. Each round is one more model request, and each request resends the whole conversation, so a turn with r rounds costs r + 1 model calls.

**The executor** is the function that maps a call to a result. Its contract is that it never raises. For a call (id, name, arguments) it returns an error result if the name is unknown, the arguments are not valid JSON, the arguments fail schema validation, a side-effect tool was not approved, or the function raises. Otherwise it returns the function's output, truncated to a maximum length so a large result cannot flood the context. An error result is information, not a crash: the model sees it and can fix the call, try another tool, or tell the user.

**Tool choice.** Most APIs let the application constrain the decision per request: `auto` (the model decides), `none` (no tool calls), `required` or `any` (at least one call), or one named tool. Forcing a tool is useful for extraction, where the "tool" is just a schema for structured output. Forcing has a cost: on Anthropic's API, `tool_choice` of type `"tool"` or `"any"` works on current Claude models but is not compatible with extended thinking (as of 2026), so for extraction with thinking on, prefer schema-constrained output (chapter [13.2](../02-structured-output/README.md)).

**Side effects.** A tool is read-only if calling it twice is harmless (look up an order) and has a side effect if it changes the world (refund, send, delete). A model's choice to call a side-effect tool can be wrong, or can be planted by text the model read (chapter [13.12](../12-guardrails/README.md)), so side-effect tools need a gate outside the model: an approval step, a policy, or both.

## Build it

The code is in [`src/tool_use.py`](src/tool_use.py). The tools work on a small fictional shop: three orders, fixed demo exchange rates (not real ones), a calculator and a refund function. The model is `FakeToolModel`, a **deterministic stand-in** for a tool-calling chat model. It is not a language model. For each clause of the request it picks the tool whose name and description share the most words with the clause, and fills arguments by type: an allowed currency code for an enum, a number for a numeric field (preferring a number right after a word of the parameter's name, so "order 1001" fills `order_id`), a quoted span for a string. Like real models, it sometimes copies a number the way the user typed it, and fixes that when an error message names the problem.

### Step 1: a tool is a schema plus a function

Writing JSON Schemas by hand is tedious and drifts out of sync with the code. SDKs usually derive them from the function's type hints and docstring. `tool_from_function` does that with Python's `inspect` and `typing` modules: `int` becomes `integer`, `float` becomes `number`, `Literal["USD", "EUR", "GBP"]` becomes an `enum`, a parameter without a default is required, and the `Args:` section of the docstring supplies descriptions.

```python
import json
from dataclasses import replace
from tool_use import (FakeToolModel, ToolExecutor, convert_currency, make_shop_tools,
                      run_tool_turn, score_first_calls, tool_from_function, validate_args)

tool = tool_from_function(convert_currency)
print(json.dumps(tool.spec(), indent=1))
```

Expected output:

```text
{
 "name": "convert_currency",
 "description": "Convert an amount of money from one currency to another (USD, EUR, GBP) at fixed rates.",
 "parameters": {
  "type": "object",
  "properties": {
   "amount": {
    "type": "number",
    "description": "the amount in the source currency"
   },
   "source": {
    "type": "string",
    "enum": [
     "USD",
     "EUR",
     "GBP"
    ],
    "description": "currency code to convert from"
   },
   "target": {
    "type": "string",
    "enum": [
     "USD",
     "EUR",
     "GBP"
    ],
    "description": "currency code to convert to"
   }
  },
  "required": [
   "amount",
   "source",
   "target"
  ],
  "additionalProperties": false
 }
}
```

This is everything the model will ever know about the function. The description is part of the prompt, so write it for the model: say what the tool does, when to use it, and the words a user would use. `additionalProperties: false` makes invented argument names an error instead of a silent no-op.

### Step 2: validate every call

A model's arguments are untrusted text. `validate_args` checks them against the schema and returns errors with JSON paths, the same idea as the validator of chapter 13.2, cut down to the keywords tool schemas use.

```python
schema = tool.parameters
for args in [{"amount": 50, "source": "USD", "target": "EUR"},
             {"amount": "1,200", "source": "usd", "target": "EUR"},
             {"amount": True, "source": "USD", "target": "EUR", "fee": 1}]:
    print(validate_args(args, schema))
```

Expected output:

```text
[]
['$.amount: expected number, got string', "$.source: 'usd' is not one of ['USD', 'EUR', 'GBP']"]
['$.amount: expected number, got boolean', "$: unexpected property 'fee'"]
```

`50` is a valid `number` (every JSON integer is a number), `True` is not, even though Python treats `True` as the integer 1.

### Step 3: an executor that never crashes

`ToolExecutor.execute` runs one call and always returns a tool message. Here are five calls that go wrong in five different ways, and one that works:

```python
tools = make_shop_tools()
executor = ToolExecutor(tools)
calls = [
    {"id": "c1", "name": "track_parcel", "arguments": '{"order_id": 1001}'},
    {"id": "c2", "name": "lookup_order", "arguments": "{order_id: 1001}"},
    {"id": "c3", "name": "lookup_order", "arguments": '{"order_id": "1001"}'},
    {"id": "c4", "name": "lookup_order", "arguments": '{"order_id": 999}'},
    {"id": "c5", "name": "refund_order", "arguments": '{"order_id": 1001, "amount": 40}'},
    {"id": "c6", "name": "lookup_order", "arguments": '{"order_id": 1001}'},
]
for c in calls:
    r = executor.execute(c)
    print(r["tool_call_id"], "ERROR" if r["is_error"] else "ok   ", r["content"])
```

Expected output:

```text
c1 ERROR Error: unknown tool 'track_parcel'. Available tools: lookup_order, convert_currency, calculate, refund_order
c2 ERROR Error: arguments are not valid JSON (Expecting property name enclosed in double quotes)
c3 ERROR Error: invalid arguments: $.order_id: expected integer, got string
c4 ERROR Error: no order with id 999
c5 ERROR Error: refund_order changes data and was not approved by the user
c6 ok    Order 1001: shipped (2026-03-02), total 40.00 USD.
```

Each failure is caught at a different layer: the tool registry (c1), the JSON parser (c2), the schema (c3), the function itself (c4, which raised `ValueError`), and the side-effect gate (c5). Every message says what was wrong in words the model can act on. "Unknown tool" lists the real names, so the model can correct a hallucinated one on the next round. Inventing tool names that do not exist is a known failure of models given large API collections ([Patil et al. 2023](#references)). The error text of c2 comes from Python's `json` module and may differ between Python versions.

The calculator tool deserves a note. The tempting implementation is `eval(expression)`, which would run any Python the model writes, including `__import__('os').system(...)`. `safe_eval` parses the expression with `ast` and evaluates only numbers, `+ - * /`, signs and parentheses; anything else raises.

### Step 4: one round trip, parallel calls and repair

`run_tool_turn` is the protocol from "The idea, precisely": call the model, run its calls, append the results, call the model again, until it answers in text or a cap on rounds is reached.

```python
for request in ["What is the status of order 1003?",
                "Status of order 1001 and order 999",
                "Convert 1,200 USD to EUR"]:
    answer, messages = run_tool_turn(FakeToolModel(), [{"role": "user", "content": request}], executor)
    print(request)
    for m in messages[1:]:
        if m["role"] == "assistant" and m["tool_calls"]:
            print("  calls:  ", [(c["id"], c["name"], c["arguments"]) for c in m["tool_calls"]])
        elif m["role"] == "tool":
            print("  result: ", m["tool_call_id"], m["content"])
    print("  answer: ", answer)
```

Expected output:

```text
What is the status of order 1003?
  calls:   [('call_1', 'lookup_order', '{"order_id": 1003}')]
  result:  call_1 Order 1003: delivered (2026-02-27), total 112.80 USD.
  answer:  Order 1003: delivered (2026-02-27), total 112.80 USD.
Status of order 1001 and order 999
  calls:   [('call_1', 'lookup_order', '{"order_id": 1001}'), ('call_2', 'lookup_order', '{"order_id": 999}')]
  result:  call_1 Order 1001: shipped (2026-03-02), total 40.00 USD.
  result:  call_2 Error: no order with id 999
  answer:  Order 1001: shipped (2026-03-02), total 40.00 USD. I could not do that: Error: no order with id 999
Convert 1,200 USD to EUR
  calls:   [('call_1', 'convert_currency', '{"amount": "1,200", "source": "USD", "target": "EUR"}')]
  result:  call_1 Error: invalid arguments: $.amount: expected number, got string
  calls:   [('call_1-retry', 'convert_currency', '{"amount": 1200.0, "source": "USD", "target": "EUR"}')]
  result:  call_1-retry 1200.00 USD = 1090.91 EUR
  answer:  1200.00 USD = 1090.91 EUR
```

The second request produced two **parallel calls** in one reply; each result carries the id of its call, which is how the model matches answers to questions when there are several. One of them failed, and the failure became part of a useful answer instead of an exception. The third request needed a **repair round**: the model copied `"1,200"` as a string, the validator rejected it with a path and a reason, and the model sent a corrected call. That cost one extra model request. Without validation, `convert_currency` would have been called with a string and raised a `TypeError` deep inside the arithmetic, or, in a less strict language, silently computed garbage.

### Step 5: measure tool choice

Tool use is a classification problem (which tool, if any) followed by an extraction problem (which arguments), and you evaluate it like one: a labelled set of requests with the expected calls. `REQUESTS` has ten, including two that need no tool and one that needs two parallel calls. `score_first_calls` reports how often the first reply names exactly the expected tools, and how often it also has exactly the expected arguments.

```python
print("good descriptions:   ", score_first_calls(FakeToolModel(), tools))
vague = [replace(t, description=d) for t, d in
         zip(tools, ["Order helper.", "Money tool.", "Math helper.", "Refund helper."])]
print("vague descriptions:  ", score_first_calls(FakeToolModel(), vague))
opaque = [replace(t, name=f"tool_{i}", description=d) for i, (t, d) in
          enumerate(zip(tools, ["Order helper.", "Money tool.", "Math helper.", "Refund helper."]))]
print("vague and bad names: ", score_first_calls(FakeToolModel(), opaque))
```

Expected output:

```text
good descriptions:    {'tool_accuracy': 1.0, 'exact_call_accuracy': 1.0}
vague descriptions:   {'tool_accuracy': 0.9, 'exact_call_accuracy': 0.9}
vague and bad names:  {'tool_accuracy': 0.2, 'exact_call_accuracy': 0.2}
```

With the good descriptions the stand-in gets every case right, which says nothing about a real model; the method is the point. With one-word descriptions it misses "How much is 80 GBP in USD?", because only the old description mentioned the currency codes. Once the names carry no meaning either, it gets only the two requests that need no tool right: it has nothing left to choose with. A real model is far better at reading intent than word overlap, but it has the same dependency: the name, the description and the parameter descriptions are all it knows about your function. When a real model picks the wrong tool, the first fix to try is the description.

`score_first_calls` scores only the first reply. In production, also count repair rounds per turn, the rate of each error type from Step 3, and end-to-end task success, because a model that needs a repair round on 30% of calls is 30% more expensive even if it gets there in the end.

### Step 6: side effects behind a gate

The refund tool is marked `side_effect=True`, so the executor runs it only if `confirm(name, arguments)` approves. In a real application `confirm` shows the user what is about to happen and waits for a click, or applies a policy (for example, auto-approve refunds below a limit).

```python
request = [{"role": "user", "content": "Refund 40 USD on order 1001"}]
answer, _ = run_tool_turn(FakeToolModel(), request, ToolExecutor(tools))
print("no approval:  ", answer)
asked = []
def approve(name, args):
    asked.append((name, args))
    return True
answer, _ = run_tool_turn(FakeToolModel(), request, ToolExecutor(tools, confirm=approve))
print("approved:     ", answer)
print("the human saw:", asked)
```

Expected output:

```text
no approval:   I could not do that: Error: refund_order changes data and was not approved by the user
approved:      Refunded 40.00 USD on order 1001.
the human saw: [('refund_order', {'order_id': 1001, 'amount': 40.0})]
```

The approval sees the validated arguments, not the model's prose, so the human approves exactly what will run. The gate is in the executor, outside the model, which is the only place it cannot be talked out of.

### Step 7: which tools earn their place

Every tool you add costs prompt tokens (its schema is in every request), adds a way to choose wrongly, and widens what can go wrong. Two measurements decide whether a tool stays: how the agent uses it, and what is lost without it. [`src/tool_selection.py`](src/tool_selection.py) reads the agent of [13.7](../07-the-agent-loop/README.md) (its ReAct loop and fake model) over 100 random "total of orders ... in a currency" tasks, with a fourth tool, `get_time`, that no task needs.

```python
import numpy as np
from tool_selection import (all_tools, ablation, make_tasks, run_all, transition_matrix, usage_frequencies)

agent_tools = all_tools()
names = [t.name for t in agent_tools]
tasks = make_tasks(100, seed=1)
results = run_all(tasks, agent_tools)
print(f"{'tool':18s} {'tasks using it':>15s} {'calls per task':>15s}")
for name, u in usage_frequencies(results, names).items():
    print(f"{name:18s} {u['tasks_using']:>15.2f} {u['calls_per_task']:>15.2f}")
states, P = transition_matrix(results, names)
print("\nP(next step | current step); rows are the current step")
print(f"{'':18s}" + "".join(f"{s[:10]:>11s}" for s in states[1:]))
for s, row in zip(states[:-1], P[:-1]):
    print(f"{s:18s}" + "".join(f"{v:>11.2f}" for v in row[1:]), f"  (rows sum to {row.sum():.0f})" if row.sum() else "  (never reached)")
```

Expected output:

```text
tool                tasks using it  calls per task
lookup_order                  1.00            2.10
convert_currency              0.64            0.64
calculate                     0.62            0.62
get_time                      0.00            0.00

P(next step | current step); rows are the current step
                   lookup_ord convert_cu  calculate   get_time      <end>
<start>                  1.00       0.00       0.00       0.00       0.00   (rows sum to 1)
lookup_order             0.52       0.08       0.30       0.00       0.10   (rows sum to 1)
convert_currency         0.00       0.00       0.00       0.00       1.00   (rows sum to 1)
calculate                0.00       0.76       0.00       0.00       0.24   (rows sum to 1)
get_time                 0.00       0.00       0.00       0.00       0.00   (never reached)
```

The usage table already flags `get_time`: no task calls it. The transition matrix is the agent's behaviour as a Markov chain. Every task starts with `lookup_order`; from there the agent looks up the next order (0.52), calculates a sum (0.30), converts a currency (0.08) or stops (0.10, the missing orders). After `calculate` it converts (0.76) or stops (0.24), and a conversion always ends the task. Rows that look wrong are bugs to chase: a tool that always loops back to itself, or a transition that should never happen.

Usage does not prove a tool is necessary, though. For that, remove each tool in turn and rerun the tasks; the drop in success is what the tool is worth.

```python
print(f"{'tool set':26s} {'success':>8s} {'drop':>6s}")
for name, r in ablation(tasks, agent_tools).items():
    print(f"{name:26s} {r['success']:>8.2f} {r['drop']:>6.2f}")
```

Expected output:

```text
tool set                    success   drop
(all tools)                    1.00   0.00
without lookup_order           0.00   1.00
without convert_currency       0.36   0.64
without calculate              0.38   0.62
without get_time               1.00   0.00
```

Without `lookup_order` nothing works. Without `convert_currency` the agent loses the tasks asked in euros or pounds (64 of 100), and without `calculate` the ones with several orders; each is a tool that earns its place. Removing `get_time` costs nothing: delete it, and its schema stops taking up tokens in every prompt. A tool that is used often but whose removal costs little may be replaceable by a cheaper step; a tool that is rarely used but whose removal costs a lot is exactly the kind you keep, so read usage and drop together. The same two numbers, usage and drop, are what you would want from production logs and an evaluation set of real tasks ([13.13](../13-evaluating-agents/README.md)), with the caveat that a tool can matter for a rare, high-stakes task that a random sample misses.

## Use it

Provider APIs implement the same protocol with different field names. Converting our tool specs is a few lines, which is worth doing once so the rest of the application uses one shape:

```python
def to_anthropic(spec):
    return {"name": spec["name"], "description": spec["description"], "input_schema": spec["parameters"]}

def to_openai(spec):
    return {"type": "function", "function": {"name": spec["name"], "description": spec["description"],
                                             "parameters": spec["parameters"], "strict": True}}

spec = tools[0].spec()
print(sorted(to_anthropic(spec)))
print(sorted(to_openai(spec)["function"]))
```

Expected output:

```text
['description', 'input_schema', 'name']
['description', 'name', 'parameters', 'strict']
```

The main differences, as of 2026:

| | Our code | Anthropic Messages API | OpenAI Chat Completions |
| --- | --- | --- | --- |
| Tool spec | `name`, `description`, `parameters` | `name`, `description`, `input_schema` | `{"type": "function", "function": {name, description, parameters}}` |
| Call in the reply | `tool_calls: [{id, name, arguments}]` | content block `{"type": "tool_use", id, name, input}` with `input` already parsed | `message.tool_calls: [{id, function: {name, arguments}}]` with `arguments` as a JSON string |
| Result | message with role `tool`, `tool_call_id` | user message with content block `{"type": "tool_result", tool_use_id, content, is_error}` | message with role `tool`, `tool_call_id` |
| Tool choice | `auto`, `none`, `required`, a name | `{"type": "auto"}`, `"any"`, `"tool"` with a name, `"none"` (forcing `any` or `tool` is not compatible with extended thinking) | `"auto"`, `"none"`, `"required"`, or a named function |

A real round trip with the Anthropic Python SDK looks like this. It needs an API key and is optional:

```python
# no-run
import anthropic

client = anthropic.Anthropic()
messages = [{"role": "user", "content": "Convert 1,200 USD to EUR"}]
response = client.messages.create(model="<current-model-id>", max_tokens=1024,
                                  tools=[to_anthropic(t.spec()) for t in tools], messages=messages)
messages.append({"role": "assistant", "content": response.content})
results = []
for block in response.content:
    if block.type == "tool_use":
        r = executor.execute({"id": block.id, "name": block.name, "arguments": json.dumps(block.input)})
        results.append({"type": "tool_result", "tool_use_id": block.id,
                        "content": r["content"], "is_error": r["is_error"]})
if results:
    messages.append({"role": "user", "content": results})
    response = client.messages.create(model="<current-model-id>", max_tokens=1024,
                                      tools=[to_anthropic(t.spec()) for t in tools], messages=messages)
print(next(b.text for b in response.content if b.type == "text"))
```

Two provider features change what you need to build. Strict or schema-constrained tool calling (available from the major providers as of 2026, for a subset of JSON Schema) makes schema errors like the `"1,200"` one rare; keep the validator anyway, for the keywords the provider does not enforce and for models that do not support it. And the model's choice of *which* tool, and the values it puts in valid fields, are never guaranteed by any API: only your evaluation set tells you how often they are right.

## Common mistakes

- **Crashing on a bad call.** An exception inside a tool, or `json.loads` on malformed arguments, takes down the whole turn. Catch everything in the executor and return it as an error result the model can read.
- **Vague names and descriptions.** "Helper." gives the model nothing to choose with. Describe what the tool does, when to use it, and the format of each argument (`"order number, for example 1001"`). Avoid two tools whose descriptions overlap.
- **Dropping the call id.** With parallel calls, results matched by position or by name get mixed up. Echo each call's id with its result.
- **Executing side effects on the model's word.** Gate refunds, emails, deletions and payments outside the model, show the approver the validated arguments, and make retried calls idempotent so a repeated call does not pay twice.
- **Keeping tools nobody uses.** Each schema costs tokens on every request and adds a way to pick wrongly. Count usage and ablate: remove a tool when usage is zero and its removal costs nothing.
- **Returning huge results.** A tool that returns a 2 MB JSON document fills the context window and the bill. Truncate, paginate, or summarise in the tool, and say in the result that it was cut.

## Summary

- A tool is a name, a description and a JSON Schema for its arguments, plus the function; the model sees only the first three, on every request.
- The protocol is a loop: the model replies with calls (id, name, JSON arguments), the application runs them and returns one result per id, until the model answers in text.
- The executor validates every call and never raises: unknown tool, bad JSON, schema errors, tool exceptions and refused side effects all become error results that let the model repair the call.
- Side-effect tools need a gate outside the model: approval or policy, on validated arguments.
- Evaluate tool use like classification plus extraction: tool accuracy, exact-argument accuracy, repair rounds and error rates on a labelled request set.
- Tools earn their place by usage and by ablation: a tool-transition matrix shows how the agent behaves, and removing each tool in turn shows what it is worth; a tool with zero usage and zero drop should go.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Karpas, E., Abend, O., Belinkov, Y., et al. (2022). MRKL Systems: A modular, neuro-symbolic architecture that combines large language models, external knowledge sources and discrete reasoning. arXiv:2205.00445. https://arxiv.org/abs/2205.00445
- Schick, T., Dwivedi-Yu, J., Dessì, R., et al. (2023). Toolformer: Language Models Can Teach Themselves to Use Tools. *NeurIPS 2023*. arXiv:2302.04761. https://arxiv.org/abs/2302.04761
- OpenAI (2023, June 13). Function calling and other API updates. https://openai.com/index/function-calling-and-other-api-updates/
- Patil, S. G., Zhang, T., Wang, X., Gonzalez, J. E. (2023). Gorilla: Large Language Model Connected with Massive APIs. arXiv:2305.15334. https://arxiv.org/abs/2305.15334
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 6, sections "Tools" and "Function calling".
- Anthropic. Tool use with Claude (documentation). https://docs.anthropic.com/en/docs/build-with-claude/tool-use
- Python Software Foundation. `ast` — Abstract Syntax Trees. https://docs.python.org/3/library/ast.html

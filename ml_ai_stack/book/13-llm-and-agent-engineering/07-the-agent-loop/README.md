# 13.7 The agent loop

> Track: **Core** · Time: ~75 min · Prerequisites: [13.6 Tool use and function calling](../06-tool-use/README.md), [13.2 Structured output](../02-structured-output/README.md)
>
> You will be able to: write a ReAct-style agent loop with a parser, a tool executor that never raises, and four guards (step budget, token budget, repeated-action detection, format-error budget); read an agent's trace to see why a run stopped; and explain why the cost of a run grows faster than its number of steps.

**Origin.** ReAct ([Yao et al. 2023](#references), arXiv 2022) prompted a language model to interleave a written reasoning step ("Thought") with an action in an external environment and the observation that came back, instead of only reasoning or only acting. Reflexion ([Shinn et al. 2023](#references)) added a loop in which the agent writes down why an attempt failed and tries again with that note. Today's provider APIs build the same loop around native tool calls ([13.6](../06-tool-use/README.md)), but the control flow is the one in this chapter.

## Why this matters

A chat model answers once. An agent answers by acting: it looks something up, reads the result, decides what to do next, and repeats until it is done. That loop is where nearly all agent failures live. The model can keep calling a tool that is down. It can ask for the same lookup forever. It can write a reply your parser cannot read. Each extra step also resends the whole conversation, so a run that goes wrong costs more and more per step. An agent without a step budget, error handling and a trace is a program that can burn money in a loop and leave you nothing to debug.

## Intuition

Think of a new employee given a task and a phone list. They do not plan everything up front. They make one call, read what they learn, and decide the next call. Someone watching would want three things: a limit on how long this can go on, a rule for what to do when a call fails, and a log of every call.

```mermaid
flowchart TD
  T[Task and tool list] --> M[Model call: read the whole transcript]
  M --> P{Parse the reply}
  P -- Final Answer --> D[Stop: answer]
  P -- format error --> E{Format-error budget left?}
  E -- no --> S1[Stop: format_errors]
  E -- yes --> O
  P -- Action --> R{Same action seen too often?}
  R -- yes --> S2[Stop: repeated_action]
  R -- no --> X[Execute tool: errors become text]
  X --> O[Append Observation to the transcript]
  O --> B{Steps or tokens left?}
  B -- no --> S3[Stop: max_steps or token_budget]
  B -- yes --> M
```

The model is stateless. Every turn it sees the system prompt, the task, and every earlier reply and observation, and nothing else. The transcript is the agent's only memory, which is why chapter [13.8](../08-memory-and-context-engineering/README.md) is about what to keep in it.

## The idea, precisely

**ReAct format.** The model writes text in a fixed shape that the application parses:

```text
Thought: why the next action
Action: tool name
Action Input: {"arg": value}
```

The application runs the tool and appends `Observation: <result>` as the next message. When the model has what it needs, it writes `Thought: ...` and `Final Answer: ...` instead. Parsing text is the oldest way to do this. Native tool calling ([13.6](../06-tool-use/README.md)) moves the same information into structured fields, and a model call that returns a tool call instead of text plays the role of `Action`.

**The loop.** With messages m₀ = (system, user task):

```text
for step = 1 .. max_steps:
    reply = model(m)                 # reads the whole transcript
    m = m + [reply]
    parse reply:
        Final Answer       -> return it
        Action + Input     -> obs = execute(action, input); m = m + ["Observation: " + obs]
        anything else      -> m = m + ["Observation: Format error ..."]
return "stopped" (the step budget ran out)
```

**Stopping conditions.** A loop needs more than one way out, because a model can fail to produce a final answer in several different ways:

| Stop reason | Trigger | What it protects against |
| --- | --- | --- |
| `final_answer` | the model writes `Final Answer:` | nothing: this is success |
| `max_steps` | the step counter reaches the budget | endless plans, a task that is too big |
| `token_budget` | tokens used so far plus the next prompt would pass a limit | a long transcript making each step expensive |
| `repeated_action` | the same (tool, arguments) is requested more than a limit | the model retrying a failure forever |
| `format_errors` | too many unparseable replies in a run | a model that cannot follow the format |

Real systems add a wall-clock deadline and a dollar budget, and a way for a human to interrupt. They are the same idea with a different counter.

**Errors are observations.** The executor never raises. An unknown tool, wrong arguments, a tool exception, and a timeout each become an `Error: ...` observation that tells the model what went wrong, as in [13.6](../06-tool-use/README.md). One distinction matters here. A **transient** error (a timeout, a rate limit, a dropped connection) may succeed if the same call is repeated, so the executor retries it itself with **exponential backoff**: wait b, then 2b, then 4b seconds. The model never sees these retries. A **permanent** error (no such order) will fail again, so it is reported to the model at once. Retrying a side-effecting tool needs more care than a read-only one, because a call that timed out may still have happened.

**Cost grows faster than steps.** Every step resends the transcript. Write P for the tokens of the system prompt and task, and aₖ for the tokens the k-th reply and its observation add. The prompt at step k has

```text
inₖ = P + a₁ + … + aₖ₋₁   tokens
```

so the input tokens of an n-step run are Σₖ inₖ = n·P + Σⱼ (n − j)·aⱼ. If every aⱼ ≈ a, that is n·P + a·n(n − 1)/2, which grows like n². Output tokens grow only like n. Providers can cache a shared prompt prefix at a lower price (chapter [13.14](../14-cost-and-latency/README.md)), which softens this but does not remove it.

**Reliability compounds.** If each step independently succeeds with probability p, a run that needs n correct steps succeeds with probability pⁿ. With p = 0.95 and n = 10 that is 0.95¹⁰ ≈ 0.60. Steps are not independent in practice, but the lesson holds: shorter runs, validated arguments and recoverable errors matter more than a slightly better model.

## Build it

The code is in [`src/agent_loop.py`](src/agent_loop.py). The tools work on a tiny fictional shop (four orders, fixed demo exchange rates, a calculator). The model is `FakeAgentModel`, a **deterministic stand-in** for an LLM: a hand-written policy that re-reads the transcript on each call, just like a real stateless model. It is not a language model. Two switches make it misbehave the way real models sometimes do: `sloppy_first` writes a malformed first reply, and `stubborn` retries a failed lookup instead of giving up. A real model is any callable from a list of messages to a string, so the loop works with one unchanged.

### Step 1: tools and argument checks

A tool has a name, a description, and typed parameters. `render()` produces the line that goes into the prompt. `check_args` is the validation from [13.6](../06-tool-use/README.md), reduced to what this chapter needs.

```python
from agent_loop import (TASKS, AgentTool, FakeAgentModel, FormatError, check_args, execute, flaky,
                        format_trace, is_success, lookup_order, make_tools, parse_reply, run_agent,
                        to_eval_trace)

tools = make_tools()
registry = {t.name: t for t in tools}
for t in tools:
    print(t.render())
print(check_args(registry["convert_currency"], {"amount": "5", "source": "USD"}))
```

Expected output:

```text
- lookup_order: Get the total (in USD) and status of an order. Arguments: {"order_id": integer}
- convert_currency: Convert money between USD, EUR and GBP. Arguments: {"amount": number, "source": string, "target": string}
- calculate: Evaluate an arithmetic expression. Arguments: {"expression": string}
["missing argument 'target'", "'amount' must be number, got '5'"]
```

### Step 2: parse the reply

`parse_reply` finds the `Thought`, `Action`, `Action Input` and `Final Answer` fields and returns a `Step`. When the reply does not fit, it raises `FormatError` with a message written for the model, because that message goes back to the model as an observation.

```python
good = 'Thought: I need the total of order 1001.\nAction: lookup_order\nAction Input: {"order_id": 1001}'
print(parse_reply(good))
print(parse_reply("Thought: done.\nFinal Answer: 42"))
for bad in ["I think the answer is 42.",
            "Thought: look it up\nAction: lookup_order",
            "Thought: x\nAction: lookup_order\nAction Input: {order_id: 1001}"]:
    try:
        parse_reply(bad)
    except FormatError as e:
        print("FormatError:", e)
```

Expected output:

```text
Step(thought='I need the total of order 1001.', action='lookup_order', action_input={'order_id': 1001}, final_answer=None)
Step(thought='done.', action=None, action_input=None, final_answer='42')
FormatError: no 'Action:' or 'Final Answer:' line
FormatError: 'Action:' must be followed by an 'Action Input:' line with a JSON object
FormatError: Action Input is not valid JSON (Expecting property name enclosed in double quotes)
```

### Step 3: an executor that never raises

`execute` returns `(observation, is_error, retries_used)`. It checks the tool name and the arguments first. Then it calls the function. A `TransientToolError` is retried with a doubling delay, and any other exception is reported at once. The `sleep` argument is injected, so a test (and this chapter) can record the delays instead of waiting. `flaky(fn, n)` wraps a function so that its first n calls fail transiently.

```python
delays = []
slow = {"lookup_order": AgentTool("lookup_order", "demo", {"order_id": "integer"}, flaky(lookup_order, 2))}
print(execute(slow, "lookup_order", {"order_id": 1001}, retries=2, backoff_s=0.5, sleep=delays.append), delays)

delays.clear()
down = {"lookup_order": AgentTool("lookup_order", "demo", {"order_id": "integer"}, flaky(lookup_order, 9))}
print(execute(down, "lookup_order", {"order_id": 1001}, retries=2, backoff_s=0.5, sleep=delays.append), delays)

print(execute(registry, "lookup_order", {"order_id": 1009}, 2, 0.5, delays.append))
print(execute(registry, "refund_order", {"order_id": 1001}, 2, 0.5, delays.append))
print(execute(registry, "convert_currency", {"amount": "5"}, 2, 0.5, delays.append))
```

Expected output:

```text
('Order 1001: total 40.00 USD, status shipped.', False, 2) [0.5, 1.0]
('Error: service temporarily unavailable (gave up after 3 attempts)', True, 2) [0.5, 1.0]
('Error: no order with id 1009', True, 0)
("Error: unknown tool 'refund_order'. Available: lookup_order, convert_currency, calculate", True, 0)
("Error: missing argument 'source'; missing argument 'target'; 'amount' must be number, got '5'", True, 0)
```

Read the five cases. Two transient failures were absorbed (delays 0.5 s and 1 s) and the model got a normal observation. Three transient failures exhausted two retries and became an error. The permanent failure was reported after zero retries. The unknown tool and the bad arguments produced messages that name what to fix. Production backoff usually adds random jitter to each delay so that many clients do not retry at the same instant.

### Step 4: the loop

`run_agent` implements the pseudocode above. It builds the system prompt, runs up to `max_steps` model calls, and records one trace entry per step with its token counts (estimated at 4 characters per token, as in [13.14](../14-cost-and-latency/README.md)). `format_trace` prints the trace.

```python
result = run_agent(FakeAgentModel(), "What is the total of orders 1001 and 1002 in EUR?", tools)
print(format_trace(result))
print(result.stop_reason, "|", result.answer)
```

Expected output:

```text
 1  173/24  lookup_order({"order_id": 1001}) -> Order 1001: total 40.00 USD, status shipped.
 2  212/24  lookup_order({"order_id": 1002}) -> Order 1002: total 25.50 USD, status shipped.
 3  251/27  calculate({"expression": "40.00 + 25.50"}) -> 65.5
 4  283/36  convert_currency({"amount": 65.5, "source": "USD", "target": "EUR"}) -> 65.50 USD = 59.55 EUR
 5  328/17  FINAL The total is 59.55 EUR.
final_answer | The total is 59.55 EUR.
```

The columns are the step, input tokens and output tokens, then what happened. Four tool calls and a final answer. Notice how the model used the previous observations: it added the two totals with the `calculate` tool and converted the sum, rather than guessing arithmetic.

The first number in each row is the prompt size, and it rises every step because the transcript grows.

```python
print([s["input_tokens"] for s in result.trace])
print("total input:", result.input_tokens, " total output:", result.output_tokens)

rows = []
for task, _ in TASKS:
    r = run_agent(FakeAgentModel(), task, tools)
    rows.append((len(r.trace), r.input_tokens, r.output_tokens))
for steps, tok_in, tok_out in sorted(rows):
    print(f"{steps} steps: {tok_in:>5} input tokens, {tok_out:>4} output tokens, ratio {tok_in / tok_out:.1f}")
```

Expected output:

```text
[173, 212, 251, 283, 328]
total input: 1247  total output: 128
2 steps:   379 input tokens,   41 output tokens, ratio 9.2
3 steps:   632 input tokens,   92 output tokens, ratio 6.9
3 steps:   633 input tokens,   77 output tokens, ratio 8.2
4 steps:   920 input tokens,   93 output tokens, ratio 9.9
5 steps:  1247 input tokens,  128 output tokens, ratio 9.7
6 steps:  1622 input tokens,  154 output tokens, ratio 10.5
```

Input tokens are about 7 to 10.5 times the output tokens, and total cost grows faster than the step count: the 6-step run used 1,776 tokens against 420 for the 2-step run, 4.2 times as many for 3 times the steps. That is the start of the n² effect from "The idea, precisely": with a large fixed prompt P the linear term still dominates at six steps, and the quadratic term takes over as runs get longer (the fake model's replies are short and similar in length, so this is a clean illustration, not a measurement of any real model).

### Step 5: the guards

Each guard turns a failure that would otherwise run on into a named stop reason. Run the same agent under different conditions:

```python
cases = [
    ("normal",                    FakeAgentModel(),                  {},                           TASKS[0][0]),
    ("malformed first reply",     FakeAgentModel(sloppy_first=True), {},                           TASKS[0][0]),
    ("... with no tolerance",     FakeAgentModel(sloppy_first=True), dict(max_format_errors=0),    TASKS[0][0]),
    ("stubborn model",            FakeAgentModel(stubborn=True),     {},                           TASKS[5][0]),
    ("... without repeat guard",  FakeAgentModel(stubborn=True),     dict(repeat_limit=None),      TASKS[5][0]),
    ("step budget of 3",          FakeAgentModel(),                  dict(max_steps=3),            TASKS[2][0]),
    ("token budget of 600",       FakeAgentModel(),                  dict(max_total_tokens=600),   TASKS[2][0]),
]
for label, model, kwargs, task in cases:
    r = run_agent(model, task, tools, **kwargs)
    print(f"{label:26} {r.stop_reason:16} steps={len(r.trace)} tokens={r.input_tokens + r.output_tokens:>4}  answer={r.answer}")
```

Expected output:

```text
normal                     final_answer     steps=2 tokens= 420  answer=The total is 112.80 USD.
malformed first reply      final_answer     steps=3 tokens= 722  answer=The total is 112.80 USD.
... with no tolerance      format_errors    steps=1 tokens= 186  answer=None
stubborn model             repeated_action  steps=4 tokens=1007  answer=None
... without repeat guard   max_steps        steps=8 tokens=2563  answer=None
step budget of 3           max_steps        steps=3 tokens= 711  answer=None
token budget of 600        token_budget     steps=2 tokens= 433  answer=None
```

Three things to see. A single malformed reply is repaired when the agent tolerates it: the parse error goes back as an observation and the next reply is fine. The stubborn model asks for order 1009, gets "no order with id 1009", and asks again. With the repeat guard the run stops at step 4 after the third identical request; without it the same run burns eight steps and about two and a half times the tokens before the step budget stops it. And the step and token budgets stop a perfectly healthy run that is simply too long for the budget, so a budget is a cost limit, not a correctness check. A stopped run returns `answer=None`. The caller must handle that: show an honest failure, escalate to a human, or retry with more budget.

The step budget is the last line of defence, so keep it. The repeat guard catches loops faster and cheaper, and it only needs the history of (tool, arguments) pairs. It cannot catch a model that varies its arguments slightly each time, which is what the token and step budgets are for.

### Step 6: the whole task set and the trace

`TASKS` holds six questions with the expected answer. The last one asks about an order that does not exist, so the right behaviour is to say so.

```python
traces = []
for task, gold in TASKS:
    r = run_agent(FakeAgentModel(), task, tools)
    ok = is_success(r, gold)
    traces.append(to_eval_trace(r, ok))
    print(f"{ok!s:5} {r.stop_reason:13} steps={len(r.trace)}  {r.answer}")
print(traces[-1])
```

Expected output:

```text
True  final_answer  steps=2  The total is 112.80 USD.
True  final_answer  steps=3  The total is 20.40 GBP.
True  final_answer  steps=5  The total is 59.55 EUR.
True  final_answer  steps=4  The total is 152.80 USD.
True  final_answer  steps=6  The total is 58.20 GBP.
True  final_answer  steps=3  I could not find order 1009 (Error: no order with id 1009), so I cannot give the total.
{'success': True, 'steps': [{'tool': 'lookup_order', 'valid_args': True}, {'tool': 'lookup_order', 'valid_args': True}], 'cost': 724}
```

`to_eval_trace` converts a run into the dictionary that [13.13](../13-evaluating-agents/README.md) reads for trajectory metrics: whether the task succeeded, the list of tool steps with a flag for valid arguments, and the cost in tokens. The same traces answer different questions. For debugging, read one trace line by line. For quality, aggregate many traces: success rate, mean steps, how often the arguments were invalid, and what each task cost.

### Step 7: plans as programs

The loop of Step 4 decides one action at a time. The alternative is to ask the model for the whole **plan** first and then run it. A plan that is just a list of sentences cannot be checked; a plan written in a small language can be checked before anything runs. [`src/plan_programs.py`](src/plan_programs.py) defines one: `call` (one tool), `seq`, `parallel`, `if` (on a saved value) and `for_each` (over a literal list), with values passed between steps through named variables. Writing the plan in a structured form is the same idea as structured output ([13.2](../02-structured-output/README.md)): the structure is what you can verify.

Planning has three decisions. *Who plans:* the same model, or a stronger one, or a person. *How fine the plan is:* a coarse plan ("look up the orders, add them, convert") needs a second step that turns each line into real calls, and a fine plan is brittle because one wrong guess early invalidates the rest. *When to re-plan:* after every observation (the loop of Step 4 is the extreme case), only on failure, or never.

First a plan the translator builds from a high-level plan in words, validated and run. The words come from a stand-in planner, and the translation from each line to tool calls is a rule table; with a real model both would be model calls.

```python
from plan_programs import call, critical_path, high_level_plan, run_plan, translate, validate

task = "What is the total of orders 1001, 1002 and 1003 in EUR?"
steps = high_level_plan(task)
print("\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps)))
plan = translate(steps)
print("validation errors:", validate(plan, tools))
run = run_plan(plan, tools)
print("\n".join(run.log))
print("answer:", run.env["answer"], "| simulated time:", run.time)
```

Expected output:

```text
1. look up the total of each order: 1001, 1002, 1003
2. add the totals
3. convert the sum to EUR
validation errors: []
lookup_order({'order_id': 1001}) -> Order 1001: total 40.00 USD, status shipped.
lookup_order({'order_id': 1002}) -> Order 1002: total 25.50 USD, status shipped.
lookup_order({'order_id': 1003}) -> Order 1003: total 112.80 USD, status shipped.
calculate({'expression': '40.00 + 25.50 + 112.80'}) -> 178.3
convert_currency({'amount': 178.3, 'source': 'USD', 'target': 'EUR'}) -> 178.30 USD = 162.09 EUR
answer: 178.30 USD = 162.09 EUR | simulated time: 5.0
```

The loop over three orders is one `for_each` node, so the plan stays the same size however many orders there are, and the variable `totals` carries the numbers from one step to the next. Now two plans that must be refused, and the validator's messages for each:

```python
weather = translate(high_level_plan("check the weather and the total of orders 1001 and 1002 in GBP"))
broken = {"type": "seq", "steps": [
    call("lookup_order", {"order_id": "x"}),
    call("convert_currency", {"amount": {"$num": "nope"}, "source": "USD"}),
    {"type": "if", "cond": {"const": True}, "then": [], "else": []},
    {"type": "for_each", "over": list(range(20)), "as": "i", "body": [call("calculate", {"expression": "1"})]}]}
for name, p in [("hallucinated step", weather), ("several mistakes", broken)]:
    print(name)
    for e in validate(p, tools):
        print("  ", e)
```

Expected output:

```text
hallucinated step
   plan.steps[0]: unknown tool 'weather_lookup'
several mistakes
   plan.steps[0]: 'order_id' must be integer, got 'x'
   plan.steps[1]: missing argument 'target'
   plan.steps[1]: variable 'nope' is used before it is set
   plan.steps[2]: the condition is constant, so the 'else' branch is unreachable
   plan.steps[3]: loop over 20 items exceeds the bound of 10
   plan makes 22 tool calls, over the budget of 12
```

Everything above was found without calling a tool. That is the point of the validator: an unknown tool, a wrongly typed or missing argument, a variable used before it is set, a branch that can never run, a loop over too many items and a plan that would exceed the call budget are all cheap to detect, and expensive (or, with side effects, harmful) to discover halfway through a run. The executor also enforces the loop bound itself, so a plan that skipped validation still stops.

The other benefit of a plan is that independent steps can run together. In a `parallel` node each branch starts from the same state and the results are merged in the order the branches are written, so the outcome does not depend on which branch happens to finish first.

```python
branches = [call("lookup_order", {"order_id": i}, extract=r"total ([\d.]+)", append="totals") for i in (1001, 1002, 1003, 1004)]
parallel = {"type": "parallel", "steps": branches}
sequential = {"type": "seq", "steps": branches}
r_par, r_seq = run_plan(parallel, tools), run_plan(sequential, tools)
print("totals, parallel:  ", r_par.env["totals"], "time", r_par.time)
print("totals, sequential:", r_seq.env["totals"], "time", r_seq.time)
print("critical path of the two plans:", critical_path(parallel), critical_path(sequential))
```

Expected output:

```text
totals, parallel:   ['40.00', '25.50', '112.80', '7.25'] time 1.0
totals, sequential: ['40.00', '25.50', '112.80', '7.25'] time 4.0
critical path of the two plans: 1.0 4.0
```

Same results in the same order, a quarter of the time when each call takes one unit. The price is that parallel steps must not depend on each other, which the validator checks (a branch cannot read a variable that only another branch sets).

**Can language models plan?** Planning means searching over sequences of actions, predicting what each will do, and backing up when a path fails. A model that writes a plan in one pass does the first two from what it has absorbed from text, and has no built-in way to backtrack; on benchmarks with formal planning problems, models do much worse than classical planners, and their plans often look plausible and are invalid ([Valmeekam et al. 2023](#references); [Kambhampati et al. 2024](#references)). The practical consequence is the design above: let the model propose, and have something that can check (a validator, a simulator, a tool, a person) decide. Reinforcement-learning planners learn a policy from a reward over many episodes in one environment: reliable where the environment is fixed and cheap to simulate, useless for a task they were not trained on. Foundation-model planners generalise to new tasks from a sentence, and fail unpredictably. Systems that work today usually combine them: a model proposes, a checker filters, and a loop re-plans from the observations.

## Use it

Production agents use the standard library for logging and a provider SDK for the model. Logging first. One JSON object per step, tied together by a run id, is the minimum that lets you search for "every run that stopped on `repeated_action`" later. Tracing products show the same data as a tree of timed spans; the information is identical.

```python
import io
import json
import logging

buffer = io.StringIO()
log = logging.getLogger("agent")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler(buffer))
log.propagate = False

result = run_agent(FakeAgentModel(stubborn=True), TASKS[5][0], tools)
for s in result.trace:
    log.info(json.dumps({"run_id": "demo-1", "step": s["step"], "kind": s["kind"], "tool": s.get("tool"),
                         "tokens_in": s["input_tokens"], "tokens_out": s["output_tokens"],
                         "error": s.get("is_error", False)}))
log.info(json.dumps({"run_id": "demo-1", "stop_reason": result.stop_reason}))

lines = [json.loads(line) for line in buffer.getvalue().splitlines()]
print(lines[0])
print(lines[-1])
print("steps that errored:", sum(line.get("error", False) for line in lines))
```

Expected output:

```text
{'run_id': 'demo-1', 'step': 1, 'kind': 'tool', 'tool': 'lookup_order', 'tokens_in': 173, 'tokens_out': 24, 'error': False}
{'run_id': 'demo-1', 'stop_reason': 'repeated_action'}
steps that errored: 2
```

Next, the model call. With a provider that supports native tool calling, the parser disappears and the model returns structured tool calls ([13.6](../06-tool-use/README.md)). The loop is otherwise the same: the same budget, the same executor, the same trace. The snippet below shows the shape for the Anthropic Messages API as of 2026; other providers differ in names but not in structure. It is not run here because it needs an API key and network access.

```python
# no-run  (optional: needs the `anthropic` package, an API key and a model name from the provider's docs)
import anthropic

client = anthropic.Anthropic()
messages = [{"role": "user", "content": task}]
for step in range(MAX_STEPS):
    response = client.messages.create(model=MODEL, max_tokens=1024, tools=TOOL_SPECS, messages=messages)
    messages.append({"role": "assistant", "content": response.content})
    if response.stop_reason != "tool_use":          # "end_turn": the model answered in text
        break
    results = []
    for block in response.content:                   # there may be several parallel calls
        if block.type == "tool_use":
            observation, is_error = execute_tool(block.name, block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": observation, "is_error": is_error})
    messages.append({"role": "user", "content": results})
```

Agent frameworks wrap exactly this loop and add their own conventions for state, handoffs and tracing. Reading their loop with this chapter in hand, look for the same five things: where the step limit is, how tool errors are reported to the model, what happens to a reply that cannot be parsed, what is logged per step, and what the caller gets back when the budget runs out.

**Resumable agents.** A long task (minutes to hours) will meet a crash, a deploy or a rate limit. Make the loop resumable: after every step, persist the state (messages, the plan, tool results, step count and budget spent) under a run id; make tool calls idempotent or record their results so a retry does not repeat a payment or an email; and on restart, load the last state and continue from the next step. Durable-execution engines (Temporal, AWS Step Functions) and agent frameworks with checkpointers (LangGraph) provide this; the requirement is the same as for checkpointed training ([14.16](../../14-ml-production/16-ml-platforms-and-cloud-ml/README.md)).

**Evaluator-optimizer.** One workflow pattern pairs two calls in a loop: a generator drafts, an evaluator scores the draft against explicit criteria and returns feedback, and the generator revises until the evaluator passes it or a round limit is hit. It works when the criteria are clear and checkable (tests pass, a schema validates, a rubric is met); see [15.16](../../15-system-design/16-ai-agent-design-patterns/README.md) for it alongside the other agent design patterns.

## Common mistakes

- **No step limit.** The one guard every agent needs. Without it a model that never writes `Final Answer` runs until you hit a rate limit or a bill.
- **Raising on tool errors.** An exception that escapes the executor ends the run and the model never gets to correct itself. Return the error as an observation, with the field name and the reason.
- **Retrying everything.** Retrying a permanent error wastes steps, and retrying a side-effecting call that may have already happened can charge a customer twice. Retry only transient, idempotent calls, and give those a cap and a growing delay.
- **Dropping the error text.** A bare "failed" tells the model nothing. "no order with id 1009" lets it stop; "unexpected argument 'id'" lets it fix the call.
- **Letting observations grow without bound.** One large tool result can fill the context for every later step. Truncate observations (this loop cuts at 300 characters) and tell the model it was truncated, or store the full text outside the prompt ([13.8](../08-memory-and-context-engineering/README.md)).
- **Treating a stop reason as an answer.** A run that stopped on a budget has `answer=None`. Code that prints `result.answer` without checking the reason shows the user nothing, or worse, a stale value.
- **Running a plan nobody checked.** A model's plan can name a tool that does not exist, skip an argument or loop without end. Validate the structure before the first call, and keep the bounds in the executor as well.
- **Judging an agent by its final answer alone.** A right answer reached by ten wasted steps and two invalid calls is a cost problem, and the trace shows it.

## Summary

- An agent is a model in a loop: read the transcript, choose an action, run it, append the observation, repeat until a final answer.
- The model is stateless. The transcript is the only memory, and the application owns it.
- Every loop needs several exits: final answer, step budget, token budget, repeated-action detection, and a limit on unparseable replies. Each gives a named stop reason, and a stopped run has no answer.
- Tool errors are observations, never exceptions. Retry only transient errors, with exponential backoff; report permanent errors to the model at once.
- Input tokens of an n-step run grow like n², because each step resends the transcript; reliability of a run decays like pⁿ. Short runs win.
- Log one structured record per step. The trace is how you debug one run and measure many.
- A plan written as a small program (call, seq, parallel, if, for_each) can be validated before any tool runs, executed with its loop bounds enforced, and run in parallel where branches are independent; models propose plans, a checker decides.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., Cao, Y. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. ICLR 2023. arXiv:2210.03629. https://arxiv.org/abs/2210.03629
- Shinn, N., Cassano, F., Berman, E., Gopinath, A., Narasimhan, K., Yao, S. (2023). Reflexion: Language Agents with Verbal Reinforcement Learning. NeurIPS 2023. arXiv:2303.11366. https://arxiv.org/abs/2303.11366
- Huyen, C. (2025). AI Engineering. O'Reilly. Chapter 6 (agents: planning, reflection and error correction, tool selection, memory).
- Anthropic (2024). Building effective agents. https://www.anthropic.com/research/building-effective-agents
- Valmeekam, K., Marquez, M., Olmo, A., Sreedharan, S., Kambhampati, S. (2023). PlanBench: an extensible benchmark for evaluating large language models on planning and reasoning about change. *NeurIPS Datasets and Benchmarks*. https://arxiv.org/abs/2206.10498
- Kambhampati, S., et al. (2024). LLMs can't plan, but can help planning in LLM-Modulo frameworks. *ICML*. https://arxiv.org/abs/2402.01817

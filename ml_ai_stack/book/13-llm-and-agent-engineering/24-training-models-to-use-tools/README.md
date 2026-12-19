# 13.24 Training models to use tools

> Track: **Deep** · Time: ~80 min · Prerequisites: [13.6 Tool use and function calling](../06-tool-use/README.md), [12.7 A GPT from scratch](../../12-llms/07-gpt-from-scratch/README.md), [12.12 Instruction tuning](../../12-llms/12-instruction-tuning/README.md), [12.25 Fine-tuning in practice](../../12-llms/25-fine-tuning-in-practice/README.md)
>
> You will be able to: write tool-use training traces with the tool's output masked out of the loss, run a model with an executor in the generation loop, use Toolformer-style filtering to keep only the calls that help, and improve a weak tool-using model with rejection-sampling fine-tuning, measuring accuracy, call rate and call validity for each kind of question.

**Origin.** Toolformer ([Schick et al. 2023](#references)) taught a language model to insert API calls into text by keeping only the sampled calls that lowered the loss of the following tokens. Fine-tuning on traces of tool use at scale followed in Gorilla ([Patil et al. 2023](#references)) and ToolLLM ([Qin et al. 2023](#references)), and fine-tuning on agent trajectories in FireAct ([Chen et al. 2023](#references)). Keeping only the model's own correct samples and training on them is the idea of STaR ([Zelikman et al. 2022](#references)) and of expert iteration more generally ([Anthony et al. 2017](#references)).

## Why this matters

Chapter [13.6](../06-tool-use/README.md) used tools from the outside: describe them in the prompt, parse the model's call, run it. That works only as well as the model's habit of calling tools at the right moment with the right arguments, and that habit is learned. Every model with native function calling was fine-tuned on traces of tool use. If you build on open models, train a small specialist, or need a model to use your own internal tools reliably, you will make such traces yourself. Two questions decide whether it works: which examples should contain a call at all, and where do correct traces come from when you cannot write thousands by hand.

## Intuition

Our toy model is a tiny character-level GPT ([12.7](../../12-llms/07-gpt-from-scratch/README.md)) that answers arithmetic: one-digit additions such as `3+4=` (easy) and two-digit multiplications such as `17*23=` (hard). A model this small can memorise the 100 easy facts but cannot learn to multiply. It can, however, learn to *copy*: write the question into a calculator call, wait for the result, and copy it out.

```mermaid
sequenceDiagram
  autonumber
  participant M as Tiny GPT
  participant X as Executor
  participant C as Calculator
  M->>X: generates "17*23=[17*23|"
  Note over X: sees the result marker "|"
  X->>C: calculator("17*23")
  C-->>X: "391" (or "E" on a bad expression)
  X->>M: appends "391]" to the text
  M->>X: continues "391" then end of line
  Note over M,X: the tool's output "391" is written by the executor, so it is masked out of the training loss
```

The model writes until it emits the result marker (step 1); the executor runs the call and writes the result into the text (steps 2 to 4); the model then writes the answer (step 5).

Three ways to get training traces, from cheapest to most demanding:

| source of traces | how | risk |
| --- | --- | --- |
| hand-written or templated | write a call into every example | the model calls tools even when it does not need to |
| filtered (Toolformer) | add a call, keep it only if it lowers the loss of the answer | needs a model that already understands the call syntax |
| self-generated (rejection sampling) | sample the model's own traces, keep the correct ones, fine-tune | only finds what the model can already sometimes do; can narrow skills |

## The idea, precisely

**Trace format.** A trace is the question, a call `[expression|`, the tool's result and `]`, then the answer and an end-of-line. In real systems the same structure is a sequence of chat messages with roles user, assistant (with a tool call), tool and assistant; the training principle is identical.

**Loss masking.** Write a trace as characters c₁ … c_T and the loss weight of predicting cₜ as wₜ. We set wₜ = 0 on the question (the model reads it but is not trained to produce it) and on the tool's result, because at inference the executor writes those characters. The loss is Σₜ wₜ · (−log p(cₜ | c₍<ₜ₎)) / Σₜ wₜ. Training on tool outputs would teach the model to *invent* results, which is the opposite of what a tool is for.

**Toolformer filtering.** Let p be a model that has seen the call syntax. For an example with question q and answer y, compare the loss of the answer without and with the call and its result r in front of it:

```text
L⁻ = −log p(y | q)          L⁺ = −log p(y | q, [call | r])          gain = L⁻ − L⁺
```

Keep the call when gain ≥ τ. A call that does not make the answer easier to predict is noise, and training on it teaches the model to call tools for no reason. [Schick et al. 2023](#references) also compare against inserting the call without its result, so that a call is credited only for the information it returns; with a deterministic calculator the two comparisons agree.

**Rejection-sampling fine-tuning.** Given questions with checkable answers, sample k traces per question from the current model at temperature T with the executor in the loop, keep the traces whose final answer is correct and whose call is valid, and fine-tune on them. Repeat. Each round can only reinforce behaviour the model sometimes shows already, which is why it starts from a model fine-tuned on a few demonstrations. The reward is a program that checks the answer, a *verifiable reward* in the sense of [12.16](../../12-llms/16-reasoning-models/README.md).

**Metrics.** For each kind of question: accuracy of the final answer, call rate (did it call), and valid-call rate (was the call well formed and accepted by the tool). A good tool-using model has high accuracy everywhere, calls when the tool helps, and almost never makes an invalid call.

## Build it

The code is in [`src/tool_learning.py`](src/tool_learning.py); the GPT is chapter 12.7's.

### Step 1: traces, masks and the tool

```python
import random
import torch
from tool_learning import *

torch.set_num_threads(1)
t = tool_trace("17*23=", 391)
print(repr(t))
mask = loss_mask(t)
print("trained on:", "".join(c if w else "." for c, w in zip(t[1:], mask)).replace("\n", "⏎"))
for expr in ("17*23", "2+3*4", "17*", "1a"):
    print(f"calculator({expr!r}) -> {calculator(expr)!r}")
train_qs = make_questions(4000, seed=0)
test_qs = make_questions(400, seed=1)
print("examples:", train_qs[:3])
```

Expected output:

```text
'17*23=[17*23|391]391\n'
trained on: .....[17*23|...]391⏎
calculator('17*23') -> '391'
calculator('2+3*4') -> '14'
calculator('17*') -> 'E'
calculator('1a') -> 'E'
examples: [('6+0=', 6, 'easy'), ('75*72=', 5400, 'hard'), ('48*71=', 3408, 'hard')]
```

The dots mark positions with zero loss weight: the question and the result `391` written by the tool. The model is trained to open the call, copy the expression, close it, and then copy the result into its answer.

### Step 2: a model that answers directly

First the baseline: the same GPT trained on direct answers only.

```python
direct = train_on(new_model(0), [direct_trace(q, a) for q, a, _ in train_qs], steps=600, batch=32)
print(evaluate(direct, test_qs, use_tool=False))
```

Expected output:

```text
{'easy': {'accuracy': 1.0, 'call_rate': 0.0, 'valid_calls': 1.0}, 'hard': {'accuracy': 0.005, 'call_rate': 0.0, 'valid_calls': 1.0}}
```

It knows the easy additions and almost none of the multiplications: 4,000 examples drawn from 8,100 possible products are far too few for a two-layer model to learn long multiplication.

### Step 3: Toolformer-style filtering

To score calls we need a model that understands the call syntax. We train one on traces where a call was added to a random half of the examples, regardless of whether it helps. Then, for 1,000 training examples, we measure how much the call and its result lower the loss of the answer.

```python
rng = random.Random(5)
mixed = [tool_trace(q, a) if rng.random() < 0.5 else direct_trace(q, a) for q, a, _ in train_qs]
scorer = train_on(new_model(0), mixed, steps=1000, batch=32)
pool = train_qs[:1000]
_, gains = toolformer_filter(scorer, pool, tau=0.0)
for kind in ("easy", "hard"):
    g = sorted(x for x, (_, _, k) in zip(gains, pool) if k == kind)
    print(f"{kind}: median gain {g[len(g) // 2]:.2f} nats, 10th-90th percentile {g[len(g) // 10]:.2f} to {g[9 * len(g) // 10]:.2f}")
print("tau   calls kept on easy   calls kept on hard")
for tau in (0.5, 1.0, 2.0, 4.0):
    kept = [(x >= tau, k) for x, (_, _, k) in zip(gains, pool)]
    e = sum(c for c, k in kept if k == "easy") / sum(k == "easy" for _, k in kept)
    h = sum(c for c, k in kept if k == "hard") / sum(k == "hard" for _, k in kept)
    print(f"{tau:3.1f}   {e:18.2f}   {h:18.2f}")
```

Expected output:

```text
easy: median gain 0.79 nats, 10th-90th percentile 0.60 to 1.27
hard: median gain 6.23 nats, 10th-90th percentile 5.01 to 7.94
tau   calls kept on easy   calls kept on hard
0.5                 0.94                 1.00
1.0                 0.25                 1.00
2.0                 0.01                 1.00
4.0                 0.00                 0.99
```

For a multiplication the call turns a hard prediction into a copy, so the answer's loss falls by several nats. For an addition the model already knows the answer, so the call adds little. A threshold of 2 nats keeps almost every call on hard questions and essentially none on easy ones. Nobody labelled which questions need a calculator: the model's own loss decided.

### Step 4: train on the filtered traces

```python
filtered, _ = toolformer_filter(scorer, train_qs, tau=2.0)
print("traces with a call:", sum(CALL in t for t in filtered), "of", len(filtered))
tooluser = train_on(new_model(1), filtered, steps=800, batch=32)
print("with the executor:   ", evaluate(tooluser, test_qs))
print("executor switched off:", evaluate(tooluser, test_qs, use_tool=False))
print(run(tooluser, ["4+5=", "38*71="]))
```

Expected output:

```text
traces with a call: 2008 of 4000
with the executor:    {'easy': {'accuracy': 1.0, 'call_rate': 0.005, 'valid_calls': 1.0}, 'hard': {'accuracy': 1.0, 'call_rate': 1.0, 'valid_calls': 1.0}}
executor switched off: {'easy': {'accuracy': 0.995, 'call_rate': 0.005, 'valid_calls': 1.0}, 'hard': {'accuracy': 0.0, 'call_rate': 1.0, 'valid_calls': 1.0}}
['4+5=9\n', '38*71=[38*71|2698]2698\n']
```

The trained model answers additions directly and calls the calculator for multiplications, and its accuracy on the hard questions jumps from near zero to every test question right. Switch the executor off and the hard accuracy collapses: the model still opens the call, but it never learned to write the result, because the result was masked out of its loss. That is the intended behaviour: the model's knowledge of multiplication is the tool.

### Step 5: rejection-sampling fine-tuning

Suppose you can afford only 100 hand-written traces. A model trained on them is unreliable at copying the expression. We sample four traces per question on 400 new questions at temperature 1, keep the correct ones, fine-tune, and repeat once.

```python
weak = train_on(new_model(2), [tool_trace(q, a) for q, a, _ in train_qs[:100]], steps=250, batch=32)
print("start: ", evaluate(weak, test_qs)["hard"])
rs_pool = make_questions(400, seed=7)
for r in range(2):
    kept = rejection_sample(weak, rs_pool, k=4, seed=r)
    weak = train_on(weak, kept, steps=250, batch=32, seed=10 + r)
    print(f"round {r + 1}: kept {len(kept)} of {4 * len(rs_pool)} samples -> {evaluate(weak, test_qs)['hard']}")
```

Expected output:

```text
start:  {'accuracy': 0.573, 'call_rate': 1.0, 'valid_calls': 1.0}
round 1: kept 1150 of 1600 samples -> {'accuracy': 0.829, 'call_rate': 1.0, 'valid_calls': 1.0}
round 2: kept 1483 of 1600 samples -> {'accuracy': 0.869, 'call_rate': 1.0, 'valid_calls': 1.0}
```

Each round turns the model's occasional successes into training data, and hard-question accuracy rises with no new human labels. Two warnings from building this step. The pool must cover every kind of question you care about: a run with a pool of multiplications only drove accuracy on additions to nearly zero, the forgetting of [12.25](../../12-llms/25-fine-tuning-in-practice/README.md). And correct samples are not the same as good samples: a trace can reach the right answer by luck, which a stronger checker (here, the valid-call test) partly guards against.

## Use it

Fine-tuning services and open-source trainers usually take tool-use data as chat messages: a user turn, an assistant turn carrying a structured tool call, a tool turn with the result, and the final assistant turn. Our traces convert directly, and the `jsonschema` library checks every record before you upload thousands of them.

```python
import json
from jsonschema import validate, ValidationError

records = [to_chat_record(q, a, call=CALL in t) for (q, a, _), t in zip(train_qs[:4], filtered[:4])]
for rec in records:
    validate(rec, CHAT_SCHEMA)
print(json.dumps(records[1]))
print("roles per record:", [[m["role"] for m in r["messages"]] for r in records])
bad = {"messages": [{"role": "robot", "content": "hi"}, {"role": "user", "content": "x"}]}
try:
    validate(bad, CHAT_SCHEMA)
except ValidationError as e:
    print("rejected:", e.message)
```

Expected output:

```text
{"messages": [{"role": "user", "content": "What is 75*72?"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": "{\"expression\": \"75*72\"}"}}]}, {"role": "tool", "tool_call_id": "call_1", "content": "5400"}, {"role": "assistant", "content": "5400"}]}
roles per record: [['user', 'assistant'], ['user', 'assistant', 'tool', 'assistant'], ['user', 'assistant', 'tool', 'assistant'], ['user', 'assistant', 'tool', 'assistant']]
rejected: 'robot' is not one of ['system', 'user', 'assistant', 'tool']
```

The trainer applies the same masking as our `loss_mask`: only assistant turns are trained, so the tool turn, like our result characters, contributes nothing to the loss. Field names differ slightly between providers, so check the documentation of the one you use.

## Common mistakes

- **Training on the tool's output.** The model learns to hallucinate results, and when the real tool returns something different the answer may follow the invented one. Mask tool turns.
- **Putting a call in every example.** The model then calls tools for questions it could answer, which costs latency and money. Filter calls by whether they help, as in step 3, or include examples where the right move is not to call.
- **Ignoring invalid calls.** A model that writes malformed arguments fails silently in production. Measure the valid-call rate and include error turns (the tool's error message, then a corrected call) in the training data.
- **Self-training on a narrow pool.** Rejection sampling reinforces whatever the pool contains and erodes the rest. Mix every task you need into the pool, and keep a regression set.
- **Trusting the final answer alone.** In multi-step agents a trace can reach the right answer through a wrong or unsafe action. Check the actions, not only the outcome, before you keep a trace.

## Summary

- Tool use is a learned habit; native function calling comes from fine-tuning on traces with calls, results and answers.
- Mask the question and the tool's output out of the loss: the model should produce calls and answers, not results.
- Toolformer filtering keeps a call only if it lowers the loss of the answer by τ nats; in the toy, with τ = 2, it kept every call on multiplications and 1 percent on additions, with no human labels.
- The filtered model reached high accuracy on hard questions by calling the calculator, answered easy ones directly, and failed without the executor because it never learned to write results.
- Rejection-sampling fine-tuning turns a model's own correct traces into training data and raised hard accuracy from about 0.57 with 100 demonstrations; the pool must cover every skill to avoid forgetting.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Schick, T., Dwivedi-Yu, J., Dessì, R., et al. (2023). Toolformer: language models can teach themselves to use tools. *NeurIPS 2023*. https://arxiv.org/abs/2302.04761
- Patil, S. G., Zhang, T., Wang, X., Gonzalez, J. E. (2023). Gorilla: large language model connected with massive APIs. https://arxiv.org/abs/2305.15334
- Qin, Y., Liang, S., Ye, Y., et al. (2023). ToolLLM: facilitating large language models to master 16000+ real-world APIs. *ICLR 2024*. https://arxiv.org/abs/2307.16789
- Chen, B., Shu, C., Shareghi, E., Collier, N., Narasimhan, K., Yao, S. (2023). FireAct: toward language agent fine-tuning. https://arxiv.org/abs/2310.05915
- Zelikman, E., Wu, Y., Mu, J., Goodman, N. D. (2022). STaR: bootstrapping reasoning with reasoning. *NeurIPS 2022*. https://arxiv.org/abs/2203.14465
- Anthony, T., Tian, Z., Barber, D. (2017). Thinking fast and slow with deep learning and tree search. *NeurIPS 2017*. https://arxiv.org/abs/1705.08439
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 6 (agents and tools) and chapter 8 (data synthesis and AI-generated data).

# 13.16 Planning an AI application

> Track: **Core** · Time: ~60 min · Prerequisites: [13.1 Prompting](../01-prompting/README.md), [13.4 Retrieval-augmented generation](../04-retrieval-augmented-generation/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md)
>
> You will be able to: decide whether an AI product is worth building and how much autonomy to give it, pick an automation stage from measured acceptance with an honest interval, estimate how much work the last few points of quality cost, and choose between prompting, retrieval and fine-tuning by diagnosing whether a failure is about information or behaviour.
>
> Reading order: this chapter needs only the chapters listed above, so you can read it (and 13.17 and 13.18) before the capstone [13.15](../15-capstone-rag-agent/README.md). It is numbered after it only so that links stay stable.

**Origin.** The decision framework here follows the product-planning part of Chip Huyen's *AI Engineering* ([Huyen 2025](#references)). Its automation ladder is the human-in-the-loop idea long used in self-driving, where systems move from assisting to acting alone as evidence accumulates. The point that most quality gains are cheap and the last ones expensive is an application of the law of diminishing returns, familiar from software and manufacturing as the "last mile". The rule that facts belong in retrieval and behaviour in fine-tuning comes from the comparison of the two in [Ovadia et al. 2024](#references), who found that retrieval beat fine-tuning at adding knowledge.

## Why this matters

Foundation models made it cheap to build a demo and no cheaper to build a product. A team that can get an impressive prototype in a weekend can still spend a year discovering that the last ten percent of quality, the cost per request, or the cost of keeping up with model changes decides whether the product survives. Most of that can be reasoned about before writing code, with a few numbers: how good is good enough, how fast does quality improve, how much autonomy has the assistant earned, and which tool fixes which failure.

## Intuition

**What changed.** Training a foundation model is out of reach for most teams, but using one is not. Using models as a service moved the work of an AI team from *model development* (collecting data, training, tuning) toward *application development* (choosing a model, prompting, retrieval, evaluating, serving). The stack has three layers: **application** (prompts, interfaces, evaluation, context), **model development** (fine-tuning, data, inference optimisation) and **infrastructure** (serving, compute, monitoring). Compared with classical ML engineering, AI engineering starts from a strong model rather than from a dataset, works with models that are bigger and slower, and has open-ended outputs that are harder to score. Compared with full-stack engineering, the order of work is reversed: you often build a product first with an existing model, collect data from its use, and only then invest in the model.

**Use cases.** The same stack serves very different products; what changes is the task and what makes it hard.

| use case | a typical task | what makes it hard | where the book teaches it |
| --- | --- | --- | --- |
| coding | complete, explain and fix code | correctness must be checked by running it | [13.11](../11-coding-and-computer-use-agents/README.md) |
| writing | draft, rewrite, summarise | quality is subjective, style must be controlled | [13.1](../01-prompting/README.md), [12.12](../../12-llms/12-instruction-tuning/README.md) |
| education | explain, quiz, adapt to the learner | a wrong explanation harms the learner | [13.8](../08-memory-and-context-engineering/README.md) |
| conversational bots | support, companions | long context, tone, safety | [13.8](../08-memory-and-context-engineering/README.md), [13.12](../12-guardrails/README.md) |
| information aggregation | answer from documents, summarise sources | finding the right passage, citing it | [13.4](../04-retrieval-augmented-generation/README.md), [13.5](../05-advanced-rag/README.md) |
| data organisation | extract fields, classify, tag | strict formats at scale | [13.2](../02-structured-output/README.md) |
| workflow automation | act through tools across systems | errors compound over steps | [13.6](../06-tool-use/README.md), [13.7](../07-the-agent-loop/README.md) |
| images and video | generate and edit media | evaluation and cost per item | outside this book's text focus |

**Should you build it?** Three questions come before any model. *Why is this worth doing?* Products fall on a ladder of urgency: a threat to the business if you do not (competitors will), an opportunity if you do, or a nice-to-have that has no clear owner. The higher the rung the more resources and patience it deserves. *Build or buy?* Build what is your differentiation or what you cannot send out of the company; buy what is commodity, and remember that every dependency on a provider is a risk you accept. *What role does AI play?* Three questions place the product. Is AI **critical** (the product fails without it) or **complementary** (it helps; the product works without it)? Is it **reactive** (answers when asked) or **proactive** (speaks first, which needs higher quality because a wrong interruption annoys)? Is the output **dynamic** (personalised, changing with each user) or **static** (the same for everyone, so it can be reviewed once)? Critical, proactive and dynamic uses demand much more evaluation than the others.

**Humans in the loop and the Crawl-Walk-Run ladder.** The safe way to give AI autonomy is in steps. In **crawl**, the AI suggests and a human decides everything. In **walk**, it acts alone on low-risk cases and a human reviews them (or the AI acts on all cases with a human review sample). In **run**, it acts alone on everything it is allowed to. You move up when measured quality, not enthusiasm, supports it, and a human can always take over.

**Defensibility.** A product built on a model anyone can call is easy to copy in its technology. What lasts is **data** (feedback and usage that competitors cannot get), **distribution** (users and channels you already own) and sometimes a technical edge in the parts around the model. Plan how your product gets better with use ([13.19](../19-user-feedback/README.md)).

## The idea, precisely

**Usefulness thresholds.** Before building, write down the bar for each group of metrics the product must meet: quality (for instance the share of answers a reviewer accepts), latency (for instance p95 time to first token), cost (per request or per user per month), and others (safety, interpretability, fairness). A prototype that fails a threshold is not a failure of the idea but a measure of the gap.

**The last mile.** Suppose each round of engineering removes a fraction f of the errors that remain. With error e₀ at the start, after k rounds

```text
e_k = e₀ (1 − f)^k          rounds to reach error e = ln(e / e₀) / ln(1 − f)
```

Going from 80 to 90 percent accuracy halves the error, and so does 90 to 95 and 95 to 97.5: each halving costs the same number of rounds, so each point of accuracy costs more than the one before. The last points are also where the hardest cases hide, so the rate f falls too, and the closed form is optimistic.

**Why you move up the ladder on a lower bound.** A measured acceptance rate p̂ = k/n is an estimate. The Wilson interval ([13.1](../01-prompting/README.md)) gives the range of true rates consistent with the data; promote the assistant only when the lower end of the interval clears the threshold of the next stage.

**Information or behaviour?** A model can fail because it *lacks information* (a private fact, a new fact, a policy it never saw) or because of its *behaviour* (wrong format, wrong tone, unwanted style, not following a procedure). Retrieval supplies information at request time. Fine-tuning changes behaviour, and it also teaches facts poorly: it is slow, hard to update and prone to inventing details. The standard order of attempts is prompt, then examples in the prompt, then retrieval for information failures, then fine-tuning for behaviour failures, and the combination if both are present. Fine-tune only after you have exhausted what prompting and retrieval can do, since fine-tuning adds data work, training cost and a model you must now maintain. If you do fine-tune, there are two ways to pick a base model. Along the **progression path** you start with the strongest model to see whether the task is feasible at all, then go smaller step by step while the quality holds. Along the **distillation path** you generate training data with a strong model, verify it ([12.24](../../12-llms/24-dataset-engineering/README.md)), and train a small model on it for lower cost ([12.17](../../12-llms/17-distillation/README.md)).

**Maintenance.** Plan for churn. Models are replaced often, prices fall, and a prompt written for one model can behave differently on its successor. Keep an evaluation set so that switching models is a measurement, not a leap, and budget for the work of switching.

## Build it

### Step 1: how much autonomy has the assistant earned?

We simulate a log in which a reviewer accepted or rejected each AI suggestion, with a true acceptance rate of 90 percent, and ask which stage the data supports. The thresholds are 60 percent for walk and 90 percent for run.

```python
import math

from planning import *

for n in (40, 200, 2000):
    log = simulate_acceptance_log(n, 0.90, seed=3)
    by_point, by_bound, (lo, hi) = stage_with_interval(log)
    print(f"n = {n:4d}: accepted {sum(log) / n:.3f}, interval [{lo:.3f}, {hi:.3f}]  stage by estimate: {by_point:5s} stage by lower bound: {by_bound}")
```

Expected output:

```text
n =   40: accepted 0.925, interval [0.801, 0.974]  stage by estimate: run   stage by lower bound: walk
n =  200: accepted 0.895, interval [0.845, 0.930]  stage by estimate: walk  stage by lower bound: walk
n = 2000: accepted 0.906, interval [0.893, 0.918]  stage by estimate: run   stage by lower bound: walk
```

With 40 suggestions the estimate (0.925) says run, and the interval reaches from 0.80 to 0.97: far too wide to say. With 200 the estimate drops below the bar. With 2,000 the estimate crosses it again, yet the lower end, 0.893, still sits just under 0.90. A true rate exactly at a threshold is never proved to clear it, so the rule is to promote when the *lower* bound clears, and to say how much more evidence you need: collecting more suggestions narrows the interval, which is cheap, while a wrong promotion costs trust.

### Step 2: the last mile

Starting at 80 percent accuracy, suppose each round of work fixes a fifth of the remaining failures. How many rounds does each target need, and does a simulation agree with the closed form?

```python
for start, target in ((0.80, 0.90), (0.90, 0.95), (0.95, 0.99), (0.99, 0.999)):
    print(f"{start:.3f} -> {target:.3f}: {steps_to_reach(start, target, 0.2):2d} rounds")
curve = simulate_last_mile(5000, 0.80, 0.2, 12, seed=0)
print("simulated accuracy after 0..12 rounds:", [round(a, 3) for a in curve])
print("closed form:                         ", [round(1 - 0.2 * 0.8 ** k, 3) for k in range(13)])
```

Expected output:

```text
0.800 -> 0.900:  4 rounds
0.900 -> 0.950:  4 rounds
0.950 -> 0.990:  8 rounds
0.990 -> 0.999: 11 rounds
simulated accuracy after 0..12 rounds: [0.8, 0.84, 0.871, 0.897, 0.919, 0.934, 0.947, 0.957, 0.966, 0.971, 0.977, 0.982, 0.986]
closed form:                          [0.8, 0.84, 0.872, 0.898, 0.918, 0.934, 0.948, 0.958, 0.966, 0.973, 0.979, 0.983, 0.986]
```

The first ten points cost 4 rounds, the next five cost 4 more, the next four cost 8, and the last nine tenths of a point cost 11. A plan that promises 99 percent on the strength of 90 percent in a month has probably not done this arithmetic. The simulation tracks the closed form to within 0.002, the difference being random draws. In practice f is not constant: the remaining cases are harder, so the real curve is flatter than this one.

### Step 3: information failure or behaviour failure?

We use the transit handbook of [13.4](../04-retrieval-augmented-generation/README.md) (20 questions whose answers exist only in the handbook) and eight general-knowledge questions that the model knows but which must be answered in a strict format (the bare lowercase answer). The stand-in model is deterministic: it knows the general facts but nothing about the handbook, it answers in a full sentence unless it was "fine-tuned", and fine-tuning in this stand-in changes only the form of answers. Four configurations: the base model, with retrieval, with fine-tuning, and both.

```python
items = make_items()
table = two_by_two(items)
print(f"{'configuration':12s} {'information questions':>22s} {'format questions':>17s}")
for name, row in table.items():
    print(f"{name:12s} {row['information']:22.2f} {row['format']:17.2f}")
a = FakeAssistant()
q = "What is the capital of France?"
print("base model says:", repr(a(q)), "->", diagnose_failure(a(q), "paris"))
print("base model on a handbook question:", repr(a(items[0].question)), "->", diagnose_failure(a(items[0].question), items[0].gold))
```

Expected output:

```text
configuration  information questions  format questions
base                           0.00              0.00
+ RAG                          0.90              0.00
+ finetune                     0.00              1.00
both                           0.90              1.00
base model says: 'The answer is Paris.' -> behaviour
base model on a handbook question: "I don't know based on the provided sources." -> information
```

The table has the shape the rule predicts. Retrieval raises the information questions from 0.00 to 0.90 and does nothing for format. Fine-tuning fixes format completely and does nothing for information, since the facts were never in the model's weights. Both together fix both. The two diagnoses below the table show how to tell them apart on a single failure: when the right content is present in the wrong form it is behaviour, and when the content is absent it is information. Sort your failures into the two bins before choosing a tool; the cheapest tool for each bin is not the same.

### Step 4: a go / no-go table

Before building, turn the thresholds into a table that the prototype is checked against. Quality uses the lower bound of an interval, as in step 1.

```python
k, n = 171, 200                                       # 171 of 200 reviewed answers accepted
lo, hi = wilson_interval(k, n)
measured = {"quality (lower bound)": lo, "p95 latency (s)": 4.0, "cost per request ($)": 0.021}
bars = {"quality (lower bound)": ("min", 0.85), "p95 latency (s)": ("max", 3.0), "cost per request ($)": ("max", 0.05)}
print(f"quality {k / n:.3f}, interval [{lo:.3f}, {hi:.3f}]")
for metric, ok in usefulness_check(measured, bars).items():
    print(f"{metric:24s} measured {measured[metric]:7.3f}  bar {bars[metric][0]} {bars[metric][1]:5.2f}  {'pass' if ok else 'FAIL'}")
```

Expected output:

```text
quality 0.855, interval [0.800, 0.897]
quality (lower bound)    measured   0.800  bar min  0.85  FAIL
p95 latency (s)          measured   4.000  bar max  3.00  FAIL
cost per request ($)     measured   0.021  bar max  0.05  pass
```

The point estimate of quality is 0.855, above the bar of 0.85, but the lower bound is not, so the prototype fails on quality as well as on latency. Writing the bar down before the prototype exists is what makes this a measurement and not an argument.

## Use it

A decision about a real product is made on real logs, but the arithmetic is the same: `scipy.stats.binomtest(...).proportion_ci(method='wilson')` gives the interval of step 1, and `math.log` the rounds of step 2.

```python
from scipy.stats import binomtest

ci = binomtest(180, 200).proportion_ci(confidence_level=0.95, method="wilson")
print("scipy Wilson 180/200:", round(ci.low, 4), round(ci.high, 4), "  ours:", [round(v, 4) for v in wilson_interval(180, 200)])
print("rounds from 0.9 to 0.99 at f = 0.2:", steps_to_reach(0.9, 0.99, 0.2), "=", math.ceil(math.log(0.1) / math.log(0.8)))
```

Expected output:

```text
scipy Wilson 180/200: 0.8506 0.9343   ours: [0.8506, 0.9343]
rounds from 0.9 to 0.99 at f = 0.2: 11 = 11
```

Frameworks for the progression from prompt to fine-tuning, such as Hugging Face `trl` and `peft` for fine-tuning and managed fine-tuning services, are optional and are used from [12.12](../../12-llms/12-instruction-tuning/README.md) and [12.13](../../12-llms/13-lora-and-peft/README.md); they need downloads and change between versions.

## Common mistakes

- **Starting from the model.** Write the thresholds for quality, latency and cost first. A demo that pleases the team says nothing about whether the product is useful.
- **Promoting on a point estimate.** A good number on 40 cases is not evidence. Move up the ladder on the lower bound of an interval.
- **Planning as if progress were linear.** Each halving of the error costs the same effort, so the plan for 99 percent should be several times the plan for 90.
- **Fine-tuning to add facts.** Facts that change or are private belong in retrieval. Fine-tune for format, tone and procedure, after prompting and retrieval are exhausted.
- **Reaching for retrieval to fix a format problem.** More documents in the prompt do not teach the model your output format. Diagnose the failure first.
- **Forgetting maintenance.** A product tied to one model version with no evaluation set cannot switch models safely.
- **Building what has no moat.** If the only value is a prompt, a competitor can copy it in an afternoon. Plan how data or distribution will compound.

## Summary

- AI engineering builds on a strong existing model: its work is on the application layer (prompts, retrieval, evaluation, serving) with model development added when needed.
- Decide before building: how urgent and defensible the product is, whether to build or buy, whether AI is critical or complementary, reactive or proactive, dynamic or static.
- Give autonomy in steps (crawl, walk, run) and promote on the lower bound of an interval: with 2,000 suggestions at a true rate of 90 percent the lower bound was still 0.893.
- Quality follows a last-mile curve: each halving of the error costs the same rounds, so 80 to 90 percent took 4 rounds and 99 to 99.9 percent took 11 under a constant fix rate.
- Information failures are fixed by retrieval and behaviour failures by fine-tuning: in the 2 by 2 table each tool fixed only its own kind, and the combination fixed both.
- Choose a base model by the progression path (strongest first, then down) or the distillation path, and plan for model churn.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 1 (building with foundation models: use cases, planning, the AI engineering stack) and Chapter 7 (when to fine-tune, fine-tuning and RAG, choosing a base model).
- Ovadia, O., Brief, M., Mishaeli, M., Elisha, O. (2024). Fine-tuning or retrieval? Comparing knowledge injection in LLMs. *EMNLP 2024*. https://arxiv.org/abs/2312.05934
- Gekhman, Z., Yona, G., Aharoni, R., et al. (2024). Does fine-tuning LLMs on new knowledge encourage hallucinations? *EMNLP 2024*. https://arxiv.org/abs/2405.05904
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association* 22(158), 209-212.
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the knowledge in a neural network. https://arxiv.org/abs/1503.02531

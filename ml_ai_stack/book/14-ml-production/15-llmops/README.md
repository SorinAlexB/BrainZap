# 14.15 LLMOps: prompts, evals and releases in production

> Track: **Core** · Time: ~65 min · Prerequisites: [14.2 Data and model versioning](../02-data-and-model-versioning/README.md), [14.9 MLOps pipelines and CI/CD for models](../09-mlops-pipelines-and-ci-cd/README.md), [13.13 Evaluating LLM apps and agents](../../13-llm-and-agent-engineering/13-evaluating-agents/README.md)
>
> You will be able to: version prompts together with their model and parameters, promote and roll back a prompt like a model, gate a release on a paired comparison over a fixed eval set, sample production traffic for online evaluation, and cache responses without serving stale answers after a change.

**Origin.** LLMOps adapts MLOps ([14.9](../09-mlops-pipelines-and-ci-cd/README.md)) to applications whose behaviour changes when a *prompt* changes, not only when a model is retrained. Registries with immutable versions and movable aliases come from model registries such as MLflow's ([MLflow docs](#references)). The sign test used for the release gate is one of the oldest nonparametric tests, going back to Arbuthnot's 1710 analysis of birth records ([Conover 1999](#references)).

## Why this matters

In an LLM application the prompt is code: a changed sentence can fix one failure and break ten others. Yet prompts often live as strings in the codebase, edited in a hurry, shipped without a test, with no record of which version produced last Tuesday's bad answer. Model providers also update models behind a stable name. LLMOps gives prompts and model choices the same discipline as any release: a version for every change, an automatic gate before production, a measured rollout, and a fast way back.

## Intuition

**What makes an LLM release.** The behaviour of one feature is fixed by: the prompt template, the model (with its exact version), the parameters (temperature, max tokens, tools) and the retrieval configuration. Version them *together*: "prompt v7" means that whole bundle.

```mermaid
flowchart LR
  DEV[Edit prompt, model or params]:::service --> REG[(Prompt registry: immutable versions)]:::data
  REG --> OFF[Offline eval on the fixed eval set]:::service
  OFF -->|"gate passes"| STG[Alias: staging]:::infra
  OFF -->|"gate fails"| X[Blocked, report regressions]:::risk
  STG --> CAN[Canary: 5% of traffic]:::infra
  CAN -->|"online scores and feedback hold"| PROD[Alias: production]:::infra
  CAN -->|"scores drop"| RB[Roll back the alias]:::risk
  PROD -.->|"sampled traces"| JUDGE[Online eval: judge and user feedback]:::note
  JUDGE -.->|"new failure cases"| OFF
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Every change becomes an immutable version, passes an offline gate, then a canary; production failures feed new cases back into the eval set.*

**Offline and online evals do different jobs.** Offline: a fixed set of inputs with expected properties, run on every change, comparable across versions. Online: a sample of real traffic scored by a judge model and by user feedback, which finds what the fixed set does not contain. Both are needed ([13.13](../../13-llm-and-agent-engineering/13-evaluating-agents/README.md), [13.19](../../13-llm-and-agent-engineering/19-user-feedback/README.md)).

**Gateways.** In production, model calls go through a gateway (a library or a proxy) that adds caching, rate limits, spend budgets, fallback and tracing in one place ([13.20](../../13-llm-and-agent-engineering/20-the-ai-engineering-toolbox/README.md)). Tools such as LiteLLM, Portkey or cloud API gateways do this; the ideas are the same.

## The idea, precisely

**Content ids.** A version's id is a hash of its content (template, model, parameters). Registering identical content twice returns the same version; any change gives a new id. Logs store the id, so every answer can be traced to the exact bundle.

**Aliases.** `production` and `staging` point at version numbers. Promoting is moving a pointer; rolling back is moving it back. The registry keeps each alias's history.

**A paired release gate.** Run baseline and candidate on the *same* n eval items. For each item compare scores: a win, a loss or a tie. Under "no difference", each non-tied item is a fair coin, so the number of wins W among m = wins + losses is Binomial(m, ½). The one-sided p-value that the candidate is worse is

```text
p = P(Binomial(m, ½) ≤ W) = Σ_{k=0..W} C(m, k) / 2^m
```

Block the release if p < α or if the mean score drops by more than a set tolerance. Pairing removes the variation between items (some questions are just hard), which makes this far more sensitive than comparing two separate averages.

**Deterministic sampling.** Sample a trace for online evaluation if hash(trace id) / 2³² < rate. The same trace gets the same decision in every service, so judge scores, logs and user feedback line up.

**Cache keys.** A cached answer is valid only for the same prompt version, the same model and the same (normalised) input. Put all three in the key; a new version then misses the cache instead of serving the old behaviour.

## Build it

The code is in [`src/llmops.py`](src/llmops.py).

### Step 1: version prompts and move aliases

```python
import numpy as np
from llmops import PromptRegistry, ResponseCache, paired_gate, render, should_sample, sign_test_p

reg = PromptRegistry()
v1 = reg.register("refund_reply", "Answer the customer politely.\nQuestion: {question}", "model-a", {"temperature": 0.2})
v2 = reg.register("refund_reply", "Answer in two sentences and cite the policy.\nQuestion: {question}", "model-a", {"temperature": 0.2})
again = reg.register("refund_reply", "Answer the customer politely.\nQuestion: {question}", "model-a", {"temperature": 0.2})
print(v1.number, v1.id, "|", v2.number, v2.id, "| re-register gives version", again.number)

reg.set_alias("refund_reply", "production", 1)
reg.set_alias("refund_reply", "production", 2)
print("production ->", reg.get("refund_reply", "production").number)
print("after rollback ->", reg.rollback("refund_reply", "production").number)
print(render(reg.get("refund_reply", "production").template, question="Can I return shoes?"))
```

Expected output:

```text
1 ce03f2f65a | 2 eaddf271fd | re-register gives version 1
production -> 2
after rollback -> 1
Answer the customer politely.
Question: Can I return shoes?
```

### Step 2: a release gate on a fixed eval set

Two candidates are scored against the current production prompt on the same 60 eval items (scores in [0, 1] from your evaluators). Candidate A is better on average but worse on a cluster of items; candidate B is a small, consistent improvement.

```python
rng = np.random.default_rng(1)
base = np.clip(rng.normal(0.75, 0.15, 60), 0, 1)
cand_a = base.copy()
cand_a[:20] -= 0.10                        # breaks one kind of question
cand_a[20:] += 0.06                        # improves the rest
cand_b = np.clip(base + rng.normal(0.02, 0.02, 60), 0, 1)
for name, cand in [("A", cand_a), ("B", cand_b)]:
    g = paired_gate(list(base), list(np.clip(cand, 0, 1)))
    print(f"{name}: wins {g['wins']}, losses {g['losses']}, mean drop {g['mean_drop']:+.3f}, "
          f"p(worse) {g['p_worse']:.3f}, pass {g['pass']}")
```

Expected output:

```text
A: wins 38, losses 20, mean drop -0.005, p(worse) 0.994, pass True
B: wins 49, losses 9, mean drop -0.018, p(worse) 1.000, pass True
```

Both pass, and the gate is right by its own rules: A wins almost twice as many items as it loses and raises the average. But A's 20 losses all fall on one kind of question. A gate on averages cannot see that; group the eval set by category and gate each group, which is exercise 3.

When is a loss pattern significant? With 30 wins and 50 losses the sign test already blocks the release at α = 0.05:

```python
print(f"{sign_test_p(30, 50):.3f}")
```

Expected output:

```text
0.016
```

### Step 3: sample production traffic for online evals

```python
sampled = [f"trace-{i}" for i in range(10_000) if should_sample(f"trace-{i}", 0.02)]
print(len(sampled), "of 10,000 sampled;", "trace-17 in sample:", should_sample("trace-17", 0.02),
      "| asked twice:", should_sample("trace-17", 0.02))
```

Expected output:

```text
191 of 10,000 sampled; trace-17 in sample: False | asked twice: False
```

About 2%, and stable: the judge, the logs and the feedback pipeline all agree on which 191 traces were evaluated.

### Step 4: a cache that respects versions

```python
cache = ResponseCache(ttl_s=3600)
k1 = cache.key(v1.id, "model-a", "Can I return shoes?")
cache.put(k1, "Yes, within 30 days.", now=0)
print(cache.get(cache.key(v1.id, "model-a", "can I  return shoes?"), now=10))
print(cache.get(cache.key(v2.id, "model-a", "Can I return shoes?"), now=10))
print(cache.get(k1, now=7200))
print("hits", cache.hits, "misses", cache.misses)
```

Expected output:

```text
Yes, within 30 days.
None
None
hits 1 misses 2
```

Whitespace and case do not matter; a new prompt version and an expired entry both miss. Exact caching pays off for repeated questions (FAQ bots, autocomplete); for paraphrases, a *semantic* cache compares embeddings and returns an answer above a similarity threshold, which needs its own eval because a near-duplicate question can need a different answer.

## Use it

MLflow and most LLM observability tools (Langfuse, LangSmith, Arize Phoenix) offer a prompt registry with versions and aliases, eval runs, and trace sampling. Optional:

```python
# no-run: needs `pip install mlflow` (3.x) and a tracking server
import mlflow

p = mlflow.genai.register_prompt(name="refund_reply", template="Answer in two sentences.\nQuestion: {{question}}")
mlflow.genai.set_prompt_alias("refund_reply", alias="production", version=p.version)
prompt = mlflow.genai.load_prompt("prompts:/refund_reply@production")
```

API names change between releases; check the current docs of whichever tool you use.

## Common mistakes

- **Versioning the template but not the model and parameters.** A temperature change is a behaviour change. Version the bundle.
- **Comparing averages of different eval runs.** Use the same items for both versions and compare item by item.
- **Gating only on the overall average.** A regression on one category can hide under gains elsewhere. Gate per category too.
- **Caching without the version in the key.** After a release, users keep getting the old prompt's answers until the cache expires.
- **Pinning to a moving model alias.** "latest" changes under you. Pin the dated model version and treat an upgrade as a release that goes through the gate.

## Summary

- A release is the bundle (template, model version, parameters, retrieval config) with a content id.
- Immutable versions plus movable aliases give promotion and one-step rollback.
- Gate releases on a paired comparison over a fixed eval set (sign test plus a mean-drop tolerance), and per category.
- Online evals sample production deterministically by trace id; failures become new offline cases.
- Cache keys include prompt version, model and normalised input.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- MLflow. *Prompt registry* and *Model registry* documentation. https://mlflow.org/docs/latest/
- Conover, W. J. (1999). *Practical Nonparametric Statistics* (3rd ed.). Wiley. Chapter 3 (the sign test).
- Shankar, S., et al. (2024). Who validates the validators? Aligning LLM-assisted evaluation of LLM outputs with human preferences. *UIST 2024*. arXiv:2404.12272. https://arxiv.org/abs/2404.12272
- Huyen, C. (2025). *AI Engineering: Building Applications with Foundation Models*. O'Reilly. Chapters on evaluation and inference optimisation.
- LiteLLM. *Proxy server (LLM gateway)*. https://docs.litellm.ai/

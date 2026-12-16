# 14.15 LLMOps: prompts, evals and releases in production

> Track: **Core** · Time: ~90 min · Prerequisites: [14.2 Data and model versioning](../02-data-and-model-versioning/README.md), [14.9 MLOps pipelines and CI/CD for models](../09-mlops-pipelines-and-ci-cd/README.md), [13.13 Evaluating LLM apps and agents](../../13-llm-and-agent-engineering/13-evaluating-agents/README.md)
>
> You will be able to: version prompts together with their model and parameters, promote and roll back a prompt like a model, gate a release on a paired comparison over a fixed eval set, sample production traffic for online evaluation, cache responses without serving stale answers after a change, set a semantic-cache threshold from its error rate, pick a cascade threshold on the cost and quality curve, detect a shift in what users ask, cap each tenant's spend, and test a model upgrade on mirrored traffic before switching.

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

**The request path of an LLM application.** A production feature is more than a prompt and a model. Each request passes through layers that each add a little latency and remove a class of failure:

```mermaid
flowchart LR
  subgraph app [Application]
    U[User request]:::client
  end
  subgraph gw [Gateway]
    B[Tenant budget and rate limit]:::service
    IG[Input guardrails: PII, injection, policy]:::service
    C[(Exact and semantic cache)]:::data
    RT[Router or cascade: cheap model first]:::service
  end
  subgraph models [Models]
    S[Small model]:::infra
    L[Large model]:::infra
  end
  OG[Output guardrails: format, safety, grounding]:::service
  OBS[Traces: version id, tokens, cost, latency, judge score, feedback]:::note
  U -->|"tenant id, input"| B
  B -->|"admitted"| IG
  B -.->|"429 or over budget"| U
  IG -->|"clean input"| C
  IG -.->|"blocked"| U
  C -->|"hit: stored answer"| OG
  C -->|"miss"| RT
  RT -->|"first try"| S
  RT -->|"low confidence: escalate"| L
  S -->|"answer"| OG
  L -->|"answer"| OG
  OG -->|"checked answer"| U
  OG -.->|"every step logs a span"| OBS
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Budgets and guardrails reject early and cheaply, the cache and the cascade cut cost, and every step writes a span so a bad answer can be traced to the exact version, model and step that produced it.*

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

**What to record per request.** Operations questions ("why did spend double on Tuesday?", "which version produced this answer?", "did the new model make answers longer?") are only answerable if every trace carries the same fields:

| Field | Answers |
| --- | --- |
| Prompt version id, model and its dated version, parameters | Which bundle produced this answer |
| Input and output tokens, cost, latency (TTFT and total) | Spend and speed per feature, per tenant, per version |
| Cache hit (exact or semantic), cascade level, guardrail verdicts | Where the request was answered or stopped |
| Sampled judge score, explicit and implicit feedback | Quality over time ([13.19](../../13-llm-and-agent-engineering/19-user-feedback/README.md)) |
| Intent or topic label | What users ask, for drift checks |

**Semantic caching is a classifier.** A semantic cache returns a stored answer when a new query's embedding is within a similarity threshold of an earlier one. Every hit is a prediction that the two queries need the same answer. A low threshold gives many hits and some wrong answers (near misses such as "cancel my order" and "cancel my subscription"); a high one gives fewer hits and almost no errors. Choose the threshold from a labelled replay of real traffic, as you would a classifier's.

**Cascades.** Send each query to a cheap model first and escalate to an expensive one when the cheap model's confidence is low ([Chen, Zaharia & Zou 2023](#references)). An escalated query pays for both calls, so the threshold trades cost against quality along a curve, and the best point depends on the price ratio and on how well confidence predicts correctness.

**Drift in what users ask.** The fixed eval set represents yesterday's traffic. When the mix of intents changes (a new product, an outage, a marketing campaign), offline scores stop predicting production quality. The *population stability index* compares category shares `e` (reference window) and `a` (current window):

```text
PSI = Σ over categories (a − e) × ln(a / e)
```

Common rules of thumb read below 0.1 as stable, 0.1 to 0.25 as worth a look, and above 0.25 as a shift that calls for new eval cases ([5.9](../../05-data-science/09-data-quality-and-labeling/README.md) uses the same index for features).

**Spend control.** LLM cost scales with usage, so one tenant's runaway script can consume a month's budget in an afternoon. Gateways enforce a request rate per tenant (a token bucket: capacity `burst`, refilled at `rate` per minute) and a dollar cap per period, refusing or downgrading requests once the cap is reached.

**Model upgrades are releases.** Providers retire model versions on published schedules. Before switching, *shadow* the new model: mirror a sample of production requests to it, do not show its answers to users, and compare it with the current model item by item with the same paired gate as an offline release.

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

### Step 5: choose a semantic-cache threshold from its errors

2,000 queries: mostly paraphrases of 40 intents with Zipf-like popularity, and 15% near misses that look like an intent but need their own answer.

```python
from llmops import TenantBudget, cascade, make_query_stream, psi, semantic_cache_replay

emb, answers = make_query_stream(2000, seed=0)
for threshold in [0.80, 0.90, 0.95, 0.98]:
    r = semantic_cache_replay(emb, answers, threshold)
    print(f"threshold {threshold:.2f}: hit rate {r['hit_rate']:.2f}, wrong answers among hits {r['wrong_share']:.3f}")
```

Expected output:

```text
threshold 0.80: hit rate 0.98, wrong answers among hits 0.234
threshold 0.90: hit rate 0.96, wrong answers among hits 0.195
threshold 0.95: hit rate 0.87, wrong answers among hits 0.062
threshold 0.98: hit rate 0.73, wrong answers among hits 0.003
```

At 0.80 almost everything hits and almost a quarter of the hits are someone else's answer. At 0.98 the cache still answers 73% of traffic and is wrong three times in a thousand. The right threshold depends on what a wrong answer costs: 0.95 may be fine for a recipe bot and unacceptable for account actions, which may need exact caching only.

### Step 6: a cascade on the cost and quality curve

5,000 queries of varying difficulty. The small model costs 0.1 units per call and the large one 1.0; escalating pays for both.

```python
difficulty = np.random.default_rng(3).beta(2, 3, 5000)
for threshold in [0.0, 0.3, 0.5, 0.7, 1.01]:
    r = cascade(difficulty, threshold, small_cost=0.1, large_cost=1.0)
    print(f"escalate below {threshold:4.2f}: accuracy {r['accuracy']:.3f}, cost {r['cost']:.3f}, escalated {r['escalated']:.2f}")
```

Expected output:

```text
escalate below 0.00: accuracy 0.630, cost 0.100, escalated 0.00
escalate below 0.30: accuracy 0.656, cost 0.199, escalated 0.10
escalate below 0.50: accuracy 0.699, cost 0.425, escalated 0.33
escalate below 0.70: accuracy 0.747, cost 0.750, escalated 0.65
escalate below 1.01: accuracy 0.778, cost 1.100, escalated 1.00
```

The last line escalates everything and pays 1.1 for the large model's accuracy, which calling the large model directly would give for 1.0. Between the ends, a threshold of 0.5 keeps two thirds of the queries on the small model and closes about a third of the gap at 42% of the cost. Where to stop is a product decision; the curve is what makes it an informed one.

### Step 7: notice that users are asking something new

```python
reference = {"refunds": 400, "shipping": 350, "account": 200, "other": 50}
normal_week = {"refunds": 390, "shipping": 360, "account": 190, "other": 60}
outage_week = {"refunds": 250, "shipping": 300, "account": 150, "other": 50, "outage": 250}
print(f"normal week PSI {psi(reference, normal_week):.3f}, outage week PSI {psi(reference, outage_week):.2f}")
```

Expected output:

```text
normal week PSI 0.003, outage week PSI 2.05
```

A quarter of the traffic is now about an outage, a topic the eval set has never seen. The judge scores may even stay flat if the judge is lenient on unfamiliar questions; the PSI alarm is what tells you to sample those traces, label some, and add them to the offline set.

### Step 8: cap a tenant's rate and spend

A tenant allowed 60 requests a minute with a burst of 10 sends one every 0.2 s for 8 s. A second tenant with a $1 monthly cap sends $0.30 requests.

```python
burst_tenant = TenantBudget(rate_per_min=60, burst=10, monthly_usd=5.0)
out = [burst_tenant.admit(now_s=i * 0.2, est_cost_usd=0.01) for i in range(40)]
print(out.count("ok"), "admitted,", out.count("rate_limited"), "rate limited")
small_budget = TenantBudget(rate_per_min=600, burst=100, monthly_usd=1.0)
print([small_budget.admit(now_s=i, est_cost_usd=0.30) for i in range(5)])
```

Expected output:

```text
17 admitted, 23 rate limited
['ok', 'ok', 'ok', 'over_budget', 'over_budget']
```

The burst of 10 passes at once, then one request per second gets through as the bucket refills. The budget guard refuses the fourth request because it would take spend past the cap, not after the cap has been passed. In a real gateway "over budget" might route to a cheaper model instead of refusing.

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
- **Setting a semantic-cache threshold by feel.** Replay labelled traffic and read the wrong-answer rate; near-miss questions are exactly the ones a loose threshold gets wrong.
- **Escalating on a confidence signal you never checked.** A cascade is only as good as the cheap model's confidence; measure how well it predicts correctness before trusting it.
- **No per-tenant limits.** One client's loop can spend the month's budget in hours. Enforce rate and spend in the gateway.
- **Switching models on a provider's deprecation date without a shadow run.** Mirror traffic to the new version weeks ahead and gate it like any release.
- **Pinning to a moving model alias.** "latest" changes under you. Pin the dated model version and treat an upgrade as a release that goes through the gate.

## Summary

- A release is the bundle (template, model version, parameters, retrieval config) with a content id.
- Immutable versions plus movable aliases give promotion and one-step rollback.
- Gate releases on a paired comparison over a fixed eval set (sign test plus a mean-drop tolerance), and per category.
- Online evals sample production deterministically by trace id; failures become new offline cases.
- Cache keys include prompt version, model and normalised input; a semantic cache is a classifier whose threshold you choose from its wrong-answer rate.
- Cascades trade cost for quality along a curve set by the escalation threshold; escalated queries pay twice.
- Log the same fields on every trace (version id, model, tokens, cost, latency, cache and guardrail outcomes, scores, intent) and watch the intent mix with PSI.
- Gateways enforce per-tenant rate limits and spend caps; model upgrades go through a shadow run and the paired gate.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- MLflow. *Prompt registry* and *Model registry* documentation. https://mlflow.org/docs/latest/
- Conover, W. J. (1999). *Practical Nonparametric Statistics* (3rd ed.). Wiley. Chapter 3 (the sign test).
- Shankar, S., et al. (2024). Who validates the validators? Aligning LLM-assisted evaluation of LLM outputs with human preferences. *UIST 2024*. arXiv:2404.12272. https://arxiv.org/abs/2404.12272
- Huyen, C. (2025). *AI Engineering: Building Applications with Foundation Models*. O'Reilly. Chapters 3 and 4 (evaluation methodology and evaluation pipelines).
- LiteLLM. *Proxy server (LLM gateway)*. https://docs.litellm.ai/
- Chen, L., Zaharia, M., & Zou, J. (2023). FrugalGPT: How to use large language models while reducing cost and improving performance. arXiv:2305.05176. https://arxiv.org/abs/2305.05176
- Bang, F. (2023). GPTCache: An open-source semantic cache for LLM applications enabling faster answers and cost savings. *NLP-OSS Workshop, EMNLP 2023*. https://aclanthology.org/2023.nlposs-1.24/
- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley. (The population stability index and its rule-of-thumb bands.)
- Huyen, C. (2025). *AI Engineering*, chapter 10: the architecture of an AI application (context, guardrails, router and gateway, caches, monitoring and orchestration) and user feedback. https://www.oreilly.com/library/view/ai-engineering/9781098166298/

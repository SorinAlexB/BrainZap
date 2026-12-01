# 13.18 AI application architecture and observability

> Track: **Core** · Time: ~80 min · Prerequisites: [13.12 Guardrails](../12-guardrails/README.md), [13.14 Cost and latency](../14-cost-and-latency/README.md), [14.8 Monitoring and drift](../../14-ml-production/08-monitoring-and-drift/README.md)
>
> You will be able to: lay out the components of a production AI application and the order in which to add them, build a gateway with fallback, quotas and cost accounting, add an output guardrail with retries and a hand-off to a human, trace a request through its steps, define a metrics catalogue and tie it to a north-star metric, and detect a changed prompt or a changed upstream model.
>
> Reading order: this chapter can be read before the capstone [13.15](../15-capstone-rag-agent/README.md); it is numbered after it only to keep links stable.

**Origin.** The incremental architecture follows the "start simple, add components when a need appears" advice in the architecture chapter of [Huyen 2025](#references). The three-pillar view of monitoring (metrics, logs, traces) and the failure-rate vocabulary (time to detect, time to repair, change failure rate) come from site-reliability engineering and the DevOps research programme ([Forsgren et al. 2018](#references); [Beyer et al. 2016](#references)). Distribution shift tests such as Kolmogorov-Smirnov are classical statistics, applied here to the lengths of model outputs ([14.8](../../14-ml-production/08-monitoring-and-drift/README.md)).

## Why this matters

A prototype is a prompt and an API call. A product is that call wrapped in everything that keeps it working when providers fail, users misbehave, costs creep, formats break and nobody remembers which prompt version is live. The components are ordinary software engineering, but the failure modes are not: a 200 response can still be wrong, the same code can behave differently next month, and the most informative logs contain text you may not be allowed to keep. This chapter builds the small, testable versions of the pieces so you know what each is for.

## Intuition

**The ladder of components.** Start with the model call and add a component only when a need shows up.

| step | component | the need | where |
| --- | --- | --- | --- |
| 0 | model call with a prompt | the demo | [13.1](../01-prompting/README.md) |
| 1 | enhance context | the model lacks information | [13.4](../04-retrieval-augmented-generation/README.md), [13.8](../08-memory-and-context-engineering/README.md) |
| 2 | guardrails on input and output | unsafe or malformed text in or out | [13.12](../12-guardrails/README.md), step 2 below |
| 3 | gateway (and router) | several models, outages, budgets | step 1 below |
| 4 | caching | repeated work costs money and time | [13.14](../14-cost-and-latency/README.md) |
| 5 | write actions | the application should do things | [13.6](../06-tool-use/README.md), [13.7](../07-the-agent-loop/README.md) |
| all | monitoring and observability | you cannot fix what you cannot see | steps 3 to 5 |

**Gateway.** A gateway is one internal interface through which every model call passes. It lets you change provider without changing application code, fall back to another provider when one fails or rate-limits (an HTTP 429), enforce per-team or per-key budgets, account for cost, and log every call in one place. Its cost is one more hop and one more thing to keep running.

**Output-quality guardrails.** Beyond safety, outputs have to be *usable*: the right format (valid JSON, a required field), non-empty, within length, not a refusal when an answer was possible. A failed check can be retried, and retries come in two flavours: *sequential* (try again after failure, which costs time) and *parallel* (send several requests at once and take the first valid one, which costs money). Some failures should not be retried at all: after several failures, or when the user is visibly complaining, hand the conversation to a human. A note on streaming: when you stream tokens to the user, an output guardrail can only run after the text has been shown, so it must either buffer, or be limited to checks that can run on a prefix.

**Monitoring and observability.** *Monitoring* tracks known quantities and alerts on them. *Observability* means the system emits enough information (metrics, logs and traces) to answer questions you did not know to ask in advance. Metrics are numbers over time (rates and percentiles); logs are records of single events; traces connect the steps of one request. For AI applications the metrics include format failures, refusals, guardrail triggers, truncated generations, conversation turns and token percentiles, each broken down by prompt version, model version and user segment. Three numbers describe how well the team copes: **mean time to detect** (MTTD) a failure, **mean time to repair** (MTTR), and the **change failure rate**, the share of releases that cause an incident. A metric earns its place by relating to what the product is for. Pick one **north-star metric** (here, minutes per session) and check which other metrics move with it.

**Drift.** Three kinds of change matter for AI applications. Your own change: someone edits the system prompt or a template. Upstream change: the model behind an API is updated. And change in what users ask. The first is caught by logging a hash of the prompt version with every request. The second and third appear as shifts in distributions you already log, such as output length, tested with a two-sample test.

**Orchestration.** A real application chains components: retrieve, rerank, generate, check, maybe call a tool and loop. An orchestrator defines the flow. What to ask of one: it should run independent steps in parallel, retry with limits, enforce time budgets, support branches and loops, hand its events to your traces and its results to your evaluation. If your flow is a fixed sequence of five calls, a plain function is enough, and an orchestration framework is a dependency you must learn and maintain without a payoff. Reach for one when the flow has many branches, long-running steps or human approvals.

## The idea, precisely

**Cost accounting.** A call costs `input_tokens × price_in + output_tokens × price_out` per million tokens ([13.14](../14-cost-and-latency/README.md)). The gateway adds the cost to a per-key total; a key whose total reaches its allowance gets no more calls.

**Retry latency and cost.** Let each attempt be valid with probability p and take time T. Sequential retries with at most k tries need an expected `(1 − (1 − p)^k) / p` calls and add up the times of all tries; parallel retries always make k calls and take the time of the fastest *valid* attempt. The chance that no attempt is valid is (1 − p)^k either way.

**Exclusive time of a span.** A span's duration includes its children. The time spent in the span itself, `duration − Σ children durations`, is its *self time*; the slowest step of a request is the span with the largest self time.

**Kolmogorov-Smirnov.** The statistic D is the largest vertical gap between the empirical distribution functions of two samples. Under no change, √(nm/(n+m)) · D follows the Kolmogorov distribution for large samples, which gives a p-value ([14.8](../../14-ml-production/08-monitoring-and-drift/README.md)).

## Build it

### Step 1: a gateway

Two fake providers, a cheap one that sometimes fails (a rate limit on its 2nd call and a server error on its 4th) and an expensive fallback that always works, behind one `complete` call. Two keys, one with a tiny budget.

```python
from app_stack import *

alpha = FakeProvider("alpha-small", SMALL, fail_on={2: RateLimited, 4: ProviderError})
beta = FakeProvider("beta-large", LARGE)
gw = Gateway([alpha, beta], quota_usd={"team-a": 0.0010, "team-b": 1.0})
requests = [("team-a", "How do I reset my password?"), ("team-a", "Where is my order?"), ("team-b", "Summarise this ticket"),
            ("team-a", "Cancel my subscription"), ("team-a", "Refund policy?"), ("team-b", "Translate this sentence")]
for key, prompt in requests:
    try:
        r = gw.complete(key, prompt)
        print(f"{key}: served by {r['provider']:11s} cost ${r['cost']:.6f}")
    except QuotaExceeded:
        print(f"{key}: blocked, quota used up")
print("spent per key:", {k: round(v, 6) for k, v in gw.spent.items()})
print("log:", [(e['provider'], e['status']) for e in gw.log])
```

Expected output:

```text
team-a: served by alpha-small cost $0.000052
team-a: served by beta-large  cost $0.000820
team-b: served by alpha-small cost $0.000051
team-a: served by beta-large  cost $0.000824
team-a: blocked, quota used up
team-b: served by alpha-small cost $0.000051
spent per key: {'team-a': 0.001696, 'team-b': 0.000103}
log: [('alpha-small', 'ok'), ('alpha-small', 'RateLimited'), ('beta-large', 'ok'), ('alpha-small', 'ok'), ('alpha-small', 'ProviderError'), ('beta-large', 'ok'), (None, 'quota'), ('alpha-small', 'ok')]
```

The second request is rate-limited by alpha, so the gateway repeats it on beta: the caller sees an answer, the log shows both attempts, and the price is that of the provider that answered. The same happens on the server error on alpha's fourth call. After the expensive fallback call team-a is over its allowance, and its next request is refused before any provider is called. The log is the record that a cost report, a quota dashboard and an incident review all read from.

### Step 2: an output guardrail with retries

The format requirement is a line `ANSWER: <text>`. When the first output fails, how should the application retry? We simulate a model whose output is valid 70 percent of the time with lognormal latency (median 2 s) and compare sequential and parallel retry with at most three tries.

```python
print(valid_output("ANSWER: 42"), valid_output("42"), valid_output("ANSWER:"), valid_output(""))
res = simulate_retries(n=4000, p_valid=0.7, max_tries=3)
print(f"{'policy':11s} {'mean latency':>13s} {'p95 latency':>12s} {'mean calls':>11s} {'no valid output':>16s}")
for name, r in res.items():
    print(f"{name:11s} {r['mean_latency']:11.2f} s {r['p95_latency']:10.2f} s {r['mean_calls']:11.2f} {r['failed']:16.4f}")
print("probability that all three attempts are invalid:", round(0.3 ** 3, 4))
for failures, msg in ((0, "thanks"), (1, "this is wrong"), (2, "ok")):
    print(f"failures {failures}, user says {msg!r}: hand off to a human = {route_to_human(failures, msg)}")
```

Expected output:

```text
True False False False
policy       mean latency  p95 latency  mean calls  no valid output
sequential         3.14 s       7.09 s        1.39           0.0245
parallel           1.74 s       3.38 s        3.00           0.0245
probability that all three attempts are invalid: 0.027
failures 0, user says 'thanks': hand off to a human = False
failures 1, user says 'this is wrong': hand off to a human = True
failures 2, user says 'ok': hand off to a human = True
```

Parallel retry cuts mean latency from 3.1 s to 1.7 s and p95 from 7.1 s to 3.4 s, and always makes three calls where sequential retry makes 1.4 on average: you buy speed with money. Both policies fail to produce a valid output for 2.5 percent of requests, equal to 0.3 cubed, because with the same number of attempts the chance that none is valid does not depend on the order. The remaining 2.5 percent is what the human hand-off is for, and a user who says the answer is wrong should not be sent through another retry at all.

### Step 3: tracing a request

A trace records the steps of one request with start, end, tokens and cost, nested the way the calls nested. We use a fake clock that the "work" advances, so the trace is deterministic.

```python
clock = FakeClock()
tracer = Tracer(clock)
with tracer.span("request"):
    with tracer.span("retrieve"):
        clock.advance(0.05)
    with tracer.span("rerank"):
        clock.advance(0.12)
    with tracer.span("generate") as s:
        clock.advance(1.40)
        s.tokens, s.cost = 820, 0.0031
    with tracer.span("guardrail") as s:
        clock.advance(0.20)
        s.tokens, s.cost = 60, 0.0002
print("\n".join(render_tree(tracer.root)))
root = tracer.root
print(f"total: {root.duration:.2f} s, {root.total('tokens'):.0f} tokens, ${root.total('cost'):.4f}")
print("slowest step by its own time:", slowest_span(root).name)
```

Expected output:

```text
request                     1770 ms  tokens     0  cost $0.00000
  retrieve                    50 ms  tokens     0  cost $0.00000
  rerank                     120 ms  tokens     0  cost $0.00000
  generate                  1400 ms  tokens   820  cost $0.00310
  guardrail                  200 ms  tokens    60  cost $0.00020
total: 1.77 s, 880 tokens, $0.0033
slowest step by its own time: generate
```

The trace shows where the time and the money went: generation takes 79 percent of the wall time and 94 percent of the cost, and the guardrail adds 0.2 s. Spans nest, so a step that itself calls a tool or another model records its children inside it, and the parent's own time excludes them. In production the same structure is stored by a tracing system (OpenTelemetry is the common standard) and joined to the logs by a request id.

### Step 4: a metrics catalogue

From a synthetic log of 5,000 requests, half with prompt version v1 and half with v2, compute the rates and percentiles, overall and by version.

```python
log = make_request_log(5000)
table = metric_table(log)
names = list(table["all"])
print(f"{'metric':22s} {'all':>9s} {'v1':>9s} {'v2':>9s}")
for n in names:
    print(f"{n:22s} {table['all'][n]:9.3f} {table['v1'][n]:9.3f} {table['v2'][n]:9.3f}")
```

Expected output:

```text
metric                       all        v1        v2
format_failure_rate        0.084     0.039     0.129
refusal_rate               0.032     0.032     0.032
guardrail_rate             0.075     0.039     0.110
stopped_rate               0.020     0.018     0.022
turns_mean                 3.552     3.523     3.580
input_tokens_p50         600.000   593.000   606.000
input_tokens_p95        1381.200  1338.050  1441.050
output_tokens_p50        181.000   182.000   179.000
output_tokens_p95        488.050   488.050   487.150
```

The overall format-failure rate of 8.4 percent hides that version 2 fails 12.9 percent of the time against 3.9 percent for version 1, a difference the overall average would never show. Always break each metric down by what you can change: prompt version, model version, route, user segment. Token percentiles belong in the catalogue because cost and latency follow the tail: the 95th percentile of input is more than twice the median here.

Which of these metrics matter? Compare each with the north-star metric, the length of the user's session, which in this simulation is driven by hidden user satisfaction.

```python
corr = north_star_correlations(log)
for k, v in sorted(corr.items(), key=lambda kv: kv[1]):
    print(f"{k:15s} {v:+.3f}")
```

Expected output:

```text
format_failure  -0.667
guardrail       -0.560
refusal         -0.305
stopped         -0.070
input_tokens    -0.018
output_tokens   +0.015
turns           +0.442
```

Format failures (-0.67), guardrail triggers (-0.56) and refusals (-0.31) move against session length, and the number of turns moves with it. The token counts do not relate to it at all, so they are cost metrics and not quality metrics. This kind of check tells you which alerts to wake someone for.

### Step 5: drift

**A changed prompt.** If every log line carries a short hash of the system prompt, an edit shows up as a change in the sequence:

```python
v1, v2 = "You are a helpful support agent.", "You are a helpful support agent. Answer in two sentences."
hashes = [prompt_hash(v1)] * 5 + [prompt_hash(v2)] * 4
print(hashes[0], hashes[-1], "change at positions:", detect_prompt_change(hashes))
```

Expected output:

```text
4324be3e ddce05d7 change at positions: [5]
```

The hash costs nothing to log, and it answers the question that comes after every incident: what changed? A change in a metric that lines up with a change in the hash is a prompt regression; one that does not is something else.

**A changed model.** An upstream update that makes answers about 16 percent longer leaves no trace in your code. We compare a week of output lengths with a reference week using the KS test, once with no change and once after the update:

```python
ref = simulate_output_lengths(2000, shift=0.0, seed=1)
same = simulate_output_lengths(2000, shift=0.0, seed=2)
upd = simulate_output_lengths(2000, shift=0.15, seed=3)
for name, cur in (("no change", same), ("after model update", upd)):
    r = length_drift_test(ref, cur)
    print(f"{name:20s} median {np.median(cur):6.1f} tokens  KS {r['ks']:.3f}  p-value {r['p_value']:.2g}  drift flagged: {r['drift']}")
```

Expected output:

```text
no change            median  176.6 tokens  KS 0.027  p-value 0.46  drift flagged: False
after model update   median  213.1 tokens  KS 0.134  p-value 6.6e-16  drift flagged: True
```

The week without a change gives D = 0.027 and a p-value of 0.46: nothing to see. After the update D is 0.134 and the p-value is of the order of 1e-16. Alert on a small p-value only together with a minimum size of the shift (here the median rose from about 177 to 213 tokens), since with enough data a trivial difference is significant. Together the hash and the distribution test tell you whether *you* changed the system or somebody upstream did.

## Use it

SciPy has the two-sample KS test, and the standard library everything needed to time a span:

```python
import time
from scipy.stats import ks_2samp

res_scipy = ks_2samp(ref, upd)
ours = length_drift_test(ref, upd)
print("KS statistic: ours", round(ours["ks"], 4), " scipy", round(float(res_scipy.statistic), 4))
print("both p-values below 1e-10:", ours["p_value"] < 1e-10, res_scipy.pvalue < 1e-10)
t0 = time.perf_counter()
sum(i * i for i in range(10_000))
print("perf_counter measures wall time of a block:", time.perf_counter() - t0 > 0)
```

Expected output:

```text
KS statistic: ours 0.1335  scipy 0.1335
both p-values below 1e-10: True True
perf_counter measures wall time of a block: True
```

For production tracing and metrics, use OpenTelemetry and a backend of your choice; for LLM-specific traces, products such as Langfuse, LangSmith and Arize Phoenix store prompts, outputs, tokens and costs with the same span model as step 3. These are optional and need a service or an account, so they appear here only as a sketch:

```python
# no-run
from opentelemetry import trace

tracer = trace.get_tracer("support-bot")
with tracer.start_as_current_span("generate") as span:
    span.set_attribute("llm.input_tokens", 820)
    span.set_attribute("prompt.version", "a1b2c3d4")
```

## Common mistakes

- **Adding a framework before you have a need.** A fixed sequence of calls is a function. Add an orchestrator for branches, loops and long-running steps.
- **No fallback and no budget.** One provider outage or one runaway loop should not take the product down or empty the account. Put both in the gateway.
- **Retrying blindly.** Sequential retries add latency and parallel retries add cost; neither helps a user who is already complaining. Cap the tries and hand off.
- **Judging a request by its status code.** A 200 response can be an empty or malformed answer. Check the output.
- **Reporting only overall averages.** A regression in one prompt version or one route disappears in the mean. Break each metric down by what you change.
- **Not versioning prompts in the logs.** Without a hash or a version number you cannot tell which change caused which shift.
- **Logging sensitive text without thought.** Prompts and outputs contain personal data; mask or sample them, and set a retention period ([13.12](../12-guardrails/README.md)).
- **Alerting on a p-value alone.** A big sample makes tiny shifts significant; also require a minimum effect size.

## Summary

- Build up in steps: model call, context, guardrails, gateway, caching, actions, and monitoring throughout; add a component when a need shows up.
- A gateway gives one interface with fallback, per-key quotas, cost accounting and a log of every call: in the example a rate limit and a server error were absorbed and an over-budget key was blocked before any provider was called.
- Output guardrails check format and emptiness; parallel retries cut p95 latency from 7.1 s to 3.4 s at 3 calls instead of 1.4; a failure rate of 0.3 cubed remains for a human hand-off.
- A trace is a tree of spans with time, tokens and cost; the slowest step is the one with the largest self time.
- A metrics catalogue is broken down by prompt version and tied to a north-star metric: format failures (-0.67) and guardrail triggers (-0.56) moved against session length, token counts did not.
- Drift is caught by logging a prompt hash and testing distributions: a 16 percent change in output length gave a KS p-value near 1e-16 while the no-change week gave 0.46.
- Orchestration frameworks pay off for branches, loops and long-running steps; for a fixed sequence a function is enough.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 10 (AI engineering architecture and user feedback: building up the architecture, monitoring and observability, AI pipeline orchestration).
- Beyer, B., Jones, C., Petoff, J., Murphy, N. R. (eds.) (2016). *Site Reliability Engineering*. O'Reilly. https://sre.google/sre-book/table-of-contents/
- Forsgren, N., Humble, J., Kim, G. (2018). *Accelerate*. IT Revolution Press.
- Massey, F. J. (1951). The Kolmogorov-Smirnov test for goodness of fit. *Journal of the American Statistical Association* 46(253), 68-78.
- OpenTelemetry documentation. https://opentelemetry.io/docs/

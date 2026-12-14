# 13.14 Cost and latency

> Track: **Deep** · Time: ~75 min · Prerequisites: [12.2 Tokenization](../../12-llms/02-tokenization/README.md), [13.7 The agent loop](../07-the-agent-loop/README.md), [13.13 Evaluating LLM apps and agents](../13-evaluating-agents/README.md)
>
> You will be able to: account for every token an application spends, derive why agent loops get expensive quadratically and how prompt caching fixes it, read latency as TTFT, TPOT and percentiles, and choose between response caching, batching and model routing with a calculator.

**Origin.** Serving systems learned to batch requests at the level of individual decoding steps ("continuous batching", [Yu et al. 2022](#references)) and to manage the attention key-value cache like virtual memory ([Kwon et al. 2023](#references)). Reusing the computation for a shared prompt prefix across requests was proposed as Prompt Cache ([Gim et al. 2023](#references)) and offered by API providers from 2024. FrugalGPT showed that a cascade of cheap-to-expensive models can match a strong model's quality at a fraction of its cost ([Chen, Zaharia and Zou 2023](#references)).

## Why this matters

A prototype that costs $0.01 per question is fine on your laptop. At 50,000 questions a day it is $15,000 a month, and if each question becomes a 20-step agent run, the bill can be fifty times that, because every step resends the whole conversation. Users are less patient than budgets: if the first word of an answer takes four seconds to appear, many leave. Cost and latency decide whether an LLM feature can ship at all, and most of the big wins (caching, batching, routing, trimming context) are engineering, not model research ([Huyen 2025](#references), chapters 9 and 10).

## Intuition

Providers bill per token, separately for input and output, and output tokens cost several times more than input tokens. Time follows the same split:

```mermaid
sequenceDiagram
  participant U as User
  participant S as Model server
  U->>S: request (input tokens)
  Note over S: prefill: read all input tokens in parallel
  S-->>U: first token (TTFT)
  loop each further output token
    Note over S: decode: one token at a time
    S-->>U: next token (TPOT apart)
  end
```

- **Optimising throughput alone.** A server can serve more requests per second and fewer good ones. Define the TTFT and TPOT objectives first, and tune for the requests that meet both (goodput).
- **Prefill** processes the whole input in parallel; its time grows with input length and sets the **time to first token (TTFT)**.
- **Decode** produces output one token at a time; each takes the **time per output token (TPOT)**. Long answers are slow mainly because of decode.

Every lever in this chapter either sends fewer tokens, sends them more cheaply, or skips the model call:

| Lever | Saves | Costs you |
| --- | --- | --- |
| Shorter prompts and outputs | Input and output tokens, both latencies | Prompt-engineering effort, risk to quality |
| Prompt (prefix) caching | Most of the price and prefill time of a repeated prefix | A stable prompt layout; a cache write premium on misses |
| Response cache (exact or semantic) | Entire calls | Stale or wrong answers, privacy risk |
| Batch API | About half the price, at providers that offer it | Hours of latency instead of seconds |
| Routing and cascades | Expensive-model calls | A router or checker that can be wrong |

## The idea, precisely

### Token accounting

For one call with input tokens x, output tokens y and prices p_in, p_out per million tokens:

```text
cost = (x · p_in + y · p_out) / 10⁶
```

With prompt caching, the input splits into uncached tokens x_u, tokens written to the cache x_w, and tokens read from it x_r, each with its own multiplier of p_in. Anthropic's published multipliers for its default 5-minute cache, for example, are 1.25× for writes and 0.1× for reads; other providers cache automatically with their own discounts (check current docs, these change):

```text
cost = (x_u · p_in + 1.25 · x_w · p_in + 0.1 · x_r · p_in + y · p_out) / 10⁶
```

Prices in this chapter's code are **illustrative**: a "small" model at $0.25 / $1.25 and a "large" one at $4 / $20 per million input / output tokens. Real price sheets change often; the ratios and the algebra are what carry over.

### Why agent loops cost O(n²)

An agent with system prompt S tokens adds s tokens of new input (a tool result) and o tokens of output at each step, and resends the whole history every time. Request i sends

```text
x_i = S + i·s + (i − 1)·o
```

so the total input over n steps is

```text
Σ_{i=1..n} x_i = n·S + s·n(n+1)/2 + o·n(n−1)/2
```

which grows with n². Worked example: S = 2,000, s = 300, o = 150, n = 20:

```text
20·2000 + 300·20·21/2 + 150·20·19/2 = 40,000 + 63,000 + 28,500 = 131,500 input tokens
```

versus 20 · 150 = 3,000 output tokens. Input dominates. With prompt caching, request i reads x_{i−1} tokens from the cache (everything request i − 1 sent) and writes only the new suffix x_i − x_{i−1} = s + o. The quadratic term is still there, but at a tenth of the price.

### Latency: TTFT, TPOT, percentiles

A useful first model of one request:

```text
TTFT  ≈ overhead + x / (prefill rate)
total ≈ TTFT + TPOT · (y − 1)
```

(Huyen writes TTFT + TPOT × y; the difference is one token.) Two consequences: a long prompt mostly hurts TTFT, and a long answer mostly hurts total time. Streaming the output does not change total time but makes TTFT the wait the user feels.

Latencies have long right tails, so report **percentiles**: p50 (the median), p95 and p99. A mean is dragged up by a few slow requests and describes nobody's experience. Service-level objectives are written as percentiles: "p95 TTFT under 1 s".

**Concurrency.** Little's law says the average number of requests in flight is L = λ · W, arrival rate times time in the system ([Little 1961](#references)). At 20 requests per second and 6 s per request you need about 120 concurrent requests' worth of capacity or rate limit.

### Caches

- **Exact cache**: key on the normalized prompt; return the stored answer. Needs an eviction policy (least recently used is common) and a time-to-live. Never cache answers that depend on the user unless the key includes the user; Huyen gives the example of one customer's membership-specific answer being served to another ([Huyen 2025](#references), chapter 10).
- **Semantic cache**: embed the prompt and return the answer of the most similar stored prompt above a threshold. It hits more often and is sometimes wrong: "reset my password" and "reset my router" are close in a bag of words.

### Batching

On a server, a batch of B requests costs roughly a fixed time plus a per-request time, so throughput B / (a + bB) rises with B while each request waits for its batch. Modern servers batch continuously, admitting new requests between decoding steps. For your own offline jobs (nightly classification, evals, backfills), providers' **batch APIs** take a file of requests and return results within hours at about half price (OpenAI, Google and Anthropic all price batch jobs at 50% off as of 2025-2026).

### Routing and cascades

- **Router**: a cheap classifier predicts whether a query needs the large model.
- **Cascade**: always try the small model first and escalate to the large model when a check on the answer fails (a verifier, a confidence score, a format check).

With small-model cost c_s, large c_l and escalation probability e, a cascade costs c_s + e · c_l per query. It beats "always large" whenever e < 1 − c_s/c_l; with c_s/c_l = 1/16 that is any escalation rate under 94%. Its quality depends entirely on how well the check catches the small model's mistakes ([Chen, Zaharia and Zou 2023](#references); [Ong et al. 2024](#references)).

### Hosted API or self-hosted open weights

The same workload can be served by calling a provider's API or by running an open-weight model on GPUs you rent or own. Neither is better in general; the choice follows from these differences:

| Question | Hosted API | Self-hosted open weights |
| --- | --- | --- |
| Quality ceiling | The best closed models | The best open models, usually a step behind at the top end |
| Price shape | Per token, no fixed cost, zero when idle | Per GPU-hour, fixed whether busy or not, cheap per token only if kept busy |
| Data residency and privacy | Data leaves your boundary under the provider's terms | Data stays inside your infrastructure |
| Fine-tuning | Limited to what the provider offers | Full control: LoRA, full fine-tuning, quantization |
| Versions | The provider can deprecate a model; you migrate on its schedule | You pin the exact weights for as long as you like |
| Latency control | Shared capacity; tail latency you do not control | You choose batch size, hardware and placement |
| Operations | None | Serving, monitoring, upgrades and on-call are yours |
| Licence | Terms of service | A spectrum: OSI-style open source (for example Apache 2.0), open weights with use restrictions (a community licence with limits on use or scale) and closed |

**What it takes to serve a model.** The weights need parameters × bytes per weight: 2 bytes at fp16, 1 at int8, 0.5 at 4-bit ([12.18](../../12-llms/18-inference-optimization/README.md)), so a 7-billion-parameter model is about 14 GB at fp16 and 3.5 GB at 4-bit. On top comes the KV cache, 2 × layers × KV heads × head dimension × context × batch × bytes, which grows with every concurrent request. **Break-even volume.** An API costs p per million tokens and nothing when idle; a replica costs F per month whether used or not and serves at most C million tokens per month. With one replica the cost lines cross at V* = F / p million tokens, and only if V* ≤ C. A cheap API can undercut a rented GPU at any volume unless the GPU is kept busy.

## Build it

The code is in [`src/llm_cost.py`](src/llm_cost.py). Model behaviour in the routing step comes from stand-in functions, not real models; prices are the illustrative ones above.

### Step 1: price one call

```python
from llm_cost import LARGE, SMALL, Usage, cost, estimate_tokens

prompt = "Summarize the following support ticket in two sentences. " * 40
x = estimate_tokens(prompt)
one = Usage(input_tokens=x, output_tokens=120)
print(f"~{x} input tokens (4 characters per token rule of thumb)")
for price in (SMALL, LARGE):
    print(f"{price.name:27} ${cost(one, price):.6f} per call, ${cost(one, price) * 50_000 * 30:,.0f} per month at 50k calls/day")
```

Expected output:

```text
~570 input tokens (4 characters per token rule of thumb)
small-model (illustrative)  $0.000293 per call, $439 per month at 50k calls/day
large-model (illustrative)  $0.004680 per call, $7,020 per month at 50k calls/day
```

The two models differ by 16× in price; the same factor shows up in every later comparison. The 4-characters rule is only a rough guide for English; code, numbers and other languages tokenize differently, so measure with the provider's tokenizer before budgeting.

### Step 2: the agent loop, with and without prompt caching

```python
from llm_cost import agent_loop_input_closed_form, agent_loop_usage

u = agent_loop_usage(system_tokens=2000, step_tokens=300, output_tokens=150, steps=20)
print("simulated input tokens:", u.input_tokens, "| closed form:", agent_loop_input_closed_form(2000, 300, 150, 20))
print(f"{'steps':>5} {'no cache':>10} {'cached':>9} {'saving':>7}")
for n in [1, 5, 10, 20, 40]:
    plain = cost(agent_loop_usage(2000, 300, 150, n), LARGE)
    cached = cost(agent_loop_usage(2000, 300, 150, n, cache=True), LARGE)
    print(f"{n:>5} {plain:>10.4f} {cached:>9.4f} {1 - cached / plain:>7.0%}")
```

Expected output:

```text
simulated input tokens: 131500 | closed form: 131500
steps   no cache    cached  saving
    1     0.0122    0.0145    -19%
    5     0.0790    0.0403     49%
   10     0.2030    0.0765     62%
   20     0.5860    0.1625     72%
   40     1.8920    0.3885     79%
```

Doubling the steps from 20 to 40 more than triples the uncached cost (quadratic growth). Caching saves more the longer the loop runs. For a single call it *costs* more, because the whole prompt is written to the cache at 1.25× and never read back; caching pays off only for prefixes that are reused, and providers also require a minimum prefix length and expire entries after a few minutes of disuse.

### Step 3: latency and percentiles

```python
from llm_cost import lognormal_latencies, percentile, request_latency, required_concurrency

for x_in, y_out in [(2_000, 50), (2_000, 600), (100_000, 50)]:
    r = request_latency(x_in, y_out)
    print(f"input {x_in:>6}, output {y_out:>3}: TTFT {r['ttft']:5.2f} s, total {r['total']:5.2f} s")

lat = lognormal_latencies(10_000, median_s=1.2, sigma=0.6, seed=0)
mean = sum(lat) / len(lat)
print(f"mean {mean:.2f} s | p50 {percentile(lat, 50):.2f} | p95 {percentile(lat, 95):.2f} | p99 {percentile(lat, 99):.2f}")
print("needed concurrency at 20 req/s, 6.6 s each:", round(required_concurrency(20, 6.6)))
```

Expected output:

```text
input   2000, output  50: TTFT  0.60 s, total  1.58 s
input   2000, output 600: TTFT  0.60 s, total 12.58 s
input 100000, output  50: TTFT 20.20 s, total 21.18 s
mean 1.44 s | p50 1.19 | p95 3.21 | p99 4.80
needed concurrency at 20 req/s, 6.6 s each: 132
```

With the model's assumed 5,000 tokens per second of prefill and 50 per second of decode, a 600-token answer takes twelve seconds, and pasting a 100,000-token document makes the user wait twenty seconds for the first word. In the latency sample, the mean (1.44 s) sits above the median and far below the p99: one request in a hundred takes four times the median. The last line is Little's law, L = λW = 20 × 6.6.

### Step 4: exact and semantic caches

```python
from llm_cost import ExactCache, SemanticCache

t = [0.0]
cache = ExactCache(capacity=2, ttl_s=60, clock=lambda: t[0])
cache.put("What are your opening hours?", "9:00 to 17:00, Monday to Friday.")
print(cache.get("what are your   opening hours?"))          # normalized key: hit
cache.put("Where is the office?", "Main Street 1.")
cache.put("Do you ship abroad?", "Yes, to the EU.")           # evicts the least recently used entry
print(cache.get("Where is the office?"), "|", cache.get("What are your opening hours?"))
t[0] = 120.0                                                  # two minutes later: past the TTL
print(cache.get("Do you ship abroad?"), "| hits", cache.hits, "misses", cache.misses)

sem = SemanticCache(threshold=0.8)
sem.put("How do I reset my password?", "Settings > Security > Reset password.")
for q in ["how do I reset my password", "How do I reset my router?", "How can I change my password?"]:
    print(f"{q!r:34} -> {sem.get(q)}")
```

Expected output:

```text
9:00 to 17:00, Monday to Friday.
Main Street 1. | None
None | hits 2 misses 2
'how do I reset my password'       -> ('Settings > Security > Reset password.', 'How do I reset my password?', 1.0000000000000002)
'How do I reset my router?'        -> ('Settings > Security > Reset password.', 'How do I reset my password?', 0.8333333333333335)
'How can I change my password?'    -> None
```

The semantic cache returned the password answer for a router question (a false hit, similarity 0.83) and missed a genuine paraphrase (a false miss). Real embedding models separate these far better than word counts, but the threshold still trades hit rate against wrong answers, so evaluate a semantic cache like any other model: on labelled pairs of "same question" and "different question".

### Step 5: batching

```python
from llm_cost import batch_throughput

for b in [1, 8, 32, 128]:
    r = batch_throughput(b, fixed_s=0.5, per_item_s=0.02)
    print(f"batch {b:>3}: {r['throughput_per_s']:5.1f} requests/s, each waits {r['batch_time_s']:.2f} s")
```

Expected output:

```text
batch   1:   1.9 requests/s, each waits 0.52 s
batch   8:  12.1 requests/s, each waits 0.66 s
batch  32:  28.1 requests/s, each waits 1.14 s
batch 128:  41.8 requests/s, each waits 3.06 s
```

Throughput grows 22× from batch 1 to 128, while each request's latency grows 6×. The ceiling is 1 / 0.02 = 50 requests per second. That is the throughput-latency trade every serving system tunes, and why offline work belongs in batch jobs.

### Step 6: routing and cascades

1,000 queries, 30% hard. The stand-in small model is right on 95% of easy and 55% of hard queries; the large one on 97% and 90%. The router is right 90% of the time; the cascade's answer check catches 80% of the small model's mistakes and wrongly rejects 5% of its correct answers.

```python
from llm_cost import evaluate_strategy, make_queries

queries = make_queries(1000, frac_hard=0.3, seed=0)
for strategy in ["small", "large", "route", "cascade"]:
    r = evaluate_strategy(queries, strategy)
    print(f"{strategy:8} accuracy {r['accuracy']:.3f}   ${r['cost_per_1k']:.2f} per 1k queries")
```

Expected output:

```text
small    accuracy 0.836   $0.45 per 1k queries
large    accuracy 0.950   $7.20 per 1k queries
route    accuracy 0.929   $2.66 per 1k queries
cascade  accuracy 0.958   $1.73 per 1k queries
```

Routing keeps most of the large model's accuracy at about a third of its cost. The cascade matches "always large" here (0.958 against 0.950: with 1,000 queries that difference is noise) at a quarter of the cost. Worked out from the stand-in probabilities, the cascade's expected accuracy is about 0.4 points above the large model's, because in this simulation the two models' errors are independent, so the small model's correct answers on queries the large one would miss are kept. With real models, errors are more correlated and checks are less reliable; measure both on your own eval set ([13.13](../13-evaluating-agents/README.md)) before trusting the numbers.

### Step 7: the calculator

`monthly_cost` combines the levers for one workload: 50,000 requests a day, 3,000 input and 300 output tokens each, on the large model.

```python
from llm_cost import monthly_cost

base = monthly_cost(50_000, 3_000, 300, LARGE)
tuned = monthly_cost(50_000, 3_000, 300, LARGE, cached_prefix_tokens=2_500, cache_hit_rate=0.9,
                     response_cache_hit_rate=0.15, batch_fraction=0.2)
print(f"baseline: ${base['monthly_usd']:,.0f}/month")
print(f"tuned:    ${tuned['monthly_usd']:,.0f}/month ({tuned['saving']:.0%} saved, {tuned['model_calls']:,.0f} model calls)")
for name, kw in [("prompt cache only", dict(cached_prefix_tokens=2_500, cache_hit_rate=0.9)),
                 ("response cache only", dict(response_cache_hit_rate=0.15)),
                 ("batch 20% only", dict(batch_fraction=0.2)),
                 ("small model instead", None)]:
    r = monthly_cost(50_000, 3_000, 300, SMALL) if kw is None else monthly_cost(50_000, 3_000, 300, LARGE, **kw)
    print(f"  {name:20} ${r['monthly_usd']:>8,.0f}")
```

Expected output:

```text
baseline: $27,000/month
tuned:    $11,647/month (57% saved, 1,275,000 model calls)
  prompt cache only    $  15,225
  response cache only  $  22,950
  batch 20% only       $  24,300
  small model instead  $   1,687
```

A shared 2,500-token prefix (instructions, tool definitions, few-shot examples) that hits the cache 90% of the time is the single biggest engineering lever here, because input dominates. Switching to the small model saves the most money, but it is a quality decision, not an engineering one: make it with an eval, not a calculator.

### Step 8: break-even against an API

[`src/self_hosting.py`](src/self_hosting.py) gives the memory arithmetic and a cost model for one serving setup. All numbers are illustrative: a GPU rents at $2.50 per hour for 80 GB, one replica of a 7B model serves 2,000 tokens per second at its working batch size, ops overhead is $1,500 per month, input is 75% of the traffic. Prices are `SMALL` and `LARGE` from Step 1.

```python
from llm_cost import LARGE, SMALL
from self_hosting import (SelfHost, api_monthly_usd, blended_price, breakeven_single_replica, breakeven_volume,
                          gpus_needed, kv_cache_gb, weights_gb)

for params in [7, 70]:
    print(f"{params}B weights: " + ", ".join(f"{p} {weights_gb(params, p):.1f} GB" for p in ["fp16", "int8", "4bit"]))
kv = kv_cache_gb(layers=32, kv_heads=32, head_dim=128, context=4096, batch=16)
kv_gqa = kv_cache_gb(layers=32, kv_heads=8, head_dim=128, context=4096, batch=16)
print(f"7B KV cache, 16 requests of 4096 tokens: {kv:.1f} GB with 32 KV heads, {kv_gqa:.1f} GB with 8 (grouped-query)")
cache70 = kv_cache_gb(80, 8, 128, 4096, 16)
print(f"GPUs (80 GB) for a 70B model plus its {cache70:.1f} GB cache (80 layers, 8 KV heads): "
      f"fp16 {gpus_needed(weights_gb(70) + cache70)}, int8 {gpus_needed(weights_gb(70, 'int8') + cache70)}")

host7 = SelfHost("7B on 1 GPU", gpus_per_replica=1)
print(f"\none replica: ${host7.replica_monthly_usd():,.0f} per month, up to {host7.replica_capacity_m_tokens():,.0f} M tokens at {host7.utilization:.0%} utilization")
print(f"blended API price: small ${blended_price(SMALL):.2f}, large ${blended_price(LARGE):.2f} per million tokens")
print("volume (M tokens/month)   API small   self-hosted 7B")
for v in [100, 1_000, 3_000, 10_000]:
    print(f"{v:>14,}   {api_monthly_usd(v, SMALL):>13,.0f}   {host7.monthly_usd(v):>10,.0f}")
print("\nbreak-even versus the small API, by utilization of the replica:")
for u in [0.2, 0.4, 0.6, 0.9]:
    h = SelfHost("7B", 1, utilization=u)
    be = breakeven_volume(h, SMALL)
    print(f"  utilization {u:.0%}: capacity {h.replica_capacity_m_tokens():>6,.0f} M tokens, break-even " + (f"{be:,.0f} M tokens/month" if be else "never"))
host70 = SelfHost("70B int8 on 2 GPUs", gpus_per_replica=2, tokens_per_s_per_replica=800)
print(f"70B at int8 on 2 GPUs against the large API: break-even {breakeven_volume(host70, LARGE):,.0f} M tokens/month "
      f"(closed form {breakeven_single_replica(host70.replica_monthly_usd() + host70.ops_usd_per_month, blended_price(LARGE)):,.0f})")
```

Expected output:

```text
7B weights: fp16 14.0 GB, int8 7.0 GB, 4bit 3.5 GB
70B weights: fp16 140.0 GB, int8 70.0 GB, 4bit 35.0 GB
7B KV cache, 16 requests of 4096 tokens: 34.4 GB with 32 KV heads, 8.6 GB with 8 (grouped-query)
GPUs (80 GB) for a 70B model plus its 21.5 GB cache (80 layers, 8 KV heads): fp16 3, int8 2

one replica: $1,825 per month, up to 2,102 M tokens at 40% utilization
blended API price: small $0.50, large $8.00 per million tokens
volume (M tokens/month)   API small   self-hosted 7B
           100              50        3,325
         1,000             500        3,325
         3,000           1,500        5,150
        10,000           5,000       10,625

break-even versus the small API, by utilization of the replica:
  utilization 20%: capacity  1,051 M tokens, break-even never
  utilization 40%: capacity  2,102 M tokens, break-even never
  utilization 60%: capacity  3,154 M tokens, break-even never
  utilization 90%: capacity  4,730 M tokens, break-even 13,955 M tokens/month
70B at int8 on 2 GPUs against the large API: break-even 648 M tokens/month (closed form 644)
```

Four things stand out. First, memory: a 7B model's weights are 14 GB at fp16 but its KV cache for 16 concurrent 4,096-token requests is 34 GB if every attention head has its own keys and values, and 8.6 GB with grouped-query attention, so the cache can outweigh the weights. A 70B model needs three 80 GB GPUs at fp16 and two at int8 once the cache is counted. Second, the shape of the cost: the API cost is proportional to volume (50 dollars at 100 million tokens), while a replica costs about 3,300 dollars a month including ops whether or not it is used, so below some volume the API wins by a wide margin. Third, utilization decides the rest. Against a cheap API at 0.50 dollars per million tokens, a replica at 20 to 60 percent utilization is never cheaper, because its cost per token at capacity (1,825 dollars over 2,102 million tokens is 0.87 dollars) is higher than the API price; only at 90 percent does it fall below, and then break-even needs about 14,000 million tokens a month. Fourth, against an expensive API at 8 dollars per million tokens, a 70B replica on two GPUs breaks even near 650 million tokens a month, matching the closed form F / p (644; the small gap is the 1 percent step of the scan). So self-hosting pays when the model you would otherwise call is expensive, the volume is high and steady, and you can keep the GPUs busy; or when privacy, fine-tuning or version pinning is a requirement rather than a cost question. All of these numbers are illustrative.

### Step 9: goodput, not throughput

Throughput counts requests served per second. A request served too slowly counts for nothing to the user, so the number to optimise is **goodput**: requests per second that meet *both* service objectives, a time to first token (TTFT) and a time per output token (TPOT) ([Zhong et al. 2024](#references)). [`src/goodput_serving.py`](src/goodput_serving.py) simulates a server with B slots, each request waiting for a slot, being prefilled, and then decoding at a step time that grows with the batch (0.025 s plus 0.4 ms per stream, the effect of Step 5). Prompts have a median of 1,000 tokens with a long tail, answers a median of 150. We run each batch size at 80 percent of the load it can sustain, with the objectives TTFT at most 1 s and TPOT at most 45 ms.

```python
from goodput_serving import batch_sweep

print(f"{'batch':>5} {'throughput req/s':>17} {'goodput req/s':>14} {'p95 TTFT':>9} {'mean TPOT':>10}")
for r in batch_sweep([4, 8, 16, 32, 48, 64, 96, 128]):
    print(f"{r['batch']:>5} {r['throughput']:>17.2f} {r['goodput']:>14.2f} {r['p95_ttft']:>8.2f}s {r['tpot'] * 1000:>8.0f}ms")
```

Expected output:

```text
batch  throughput req/s  goodput req/s  p95 TTFT  mean TPOT
    4              0.66           0.30     8.88s       26ms
    8              1.09           0.82     2.87s       27ms
   16              2.04           1.93     1.10s       30ms
   32              3.61           3.58     0.41s       33ms
   48              4.67           4.65     0.42s       37ms
   64              5.75           4.93     0.45s       41ms
   96              6.93           2.17     0.46s       47ms
  128              7.63           1.46     0.50s       52ms
```

Throughput climbs with the batch all the way to 128 slots, the way Step 5 said it would. Goodput follows it to a peak around 64 and then collapses: past that point the step time exceeds 45 ms for nearly every request, so the server is busier than ever and delivers almost nothing the user would call fast enough. At small batches the failure is the other one, in the TTFT column: requests queue for a slot. Goodput has a maximum in between, and finding it means measuring against the objectives you actually promised. Report it next to cost: cost per *good* request is what you pay for service you can sell.

### Step 10: separating prefill from decode

Prefill (reading the prompt) is compute-bound and decode (producing tokens) is memory-bound, and when one worker does both they interfere: while a long prompt is being prefilled, every other request on that worker produces no tokens, which shows up as a spike in TPOT for them. **Disaggregation** (as in [Zhong et al. 2024](#references)) puts prefill and decode on different instances and moves the KV cache from one to the other at the price of a transfer. Each pool can then be sized and tuned for its own job. The simulation below gives four GPUs to the same workload (8 requests per second for two minutes) in five ways: four shared servers that each prefill-then-decode, and the three ways to split four instances into prefill and decode pools. Moving the KV cache costs a constant 50 ms.

```python
import numpy as np
from goodput_serving import best_pool_split, goodput, make_workload, simulate_shared

reqs = make_workload(8.0, 120.0, seed=1)
slo_ttft, slo_tpot = 1.0, 0.045
shared = [x for k in range(4) for x in simulate_shared(reqs[k::4])]
print(f"{len(reqs)} requests; objectives: TTFT <= {slo_ttft} s, TPOT <= {slo_tpot * 1000:.0f} ms")
print(f"{'setup':22s} {'p95 TTFT':>9s} {'p95 TPOT':>9s} {'goodput req/s':>14s}")
print(f"{'4 shared servers':22s} {np.percentile([a for a, _ in shared], 95):>8.2f}s {np.percentile([b for _, b in shared], 95) * 1000:>7.0f}ms {goodput(shared, 120.0, slo_ttft, slo_tpot):>14.2f}")
rows = best_pool_split(reqs, 4, 120.0, slo_ttft, slo_tpot)
for r in rows:
    print(f"{str(r['prefill']) + ' prefill + ' + str(r['decode']) + ' decode':22s} {r['p95_ttft']:>8.2f}s {r['p95_tpot'] * 1000:>7.0f}ms {r['goodput']:>14.2f}")
best = max(rows, key=lambda r: r["goodput"])
print(f"best split: {best['prefill']}:{best['decode']}")
```

Expected output:

```text
940 requests; objectives: TTFT <= 1.0 s, TPOT <= 45 ms
setup                   p95 TTFT  p95 TPOT  goodput req/s
4 shared servers           0.66s      63ms           3.85
1 prefill + 3 decode      39.50s      30ms           0.19
2 prefill + 2 decode       1.02s      37ms           7.38
3 prefill + 1 decode      62.36s      38ms           0.42
best split: 2:2
```

Two things stand out. First, the decode stall disappears: with separate pools the 95th-percentile TPOT falls from 63 ms to 30 to 38 ms, because no prefill ever interrupts a stream; this is the effect disaggregation is built for. Second, the split matters more than the principle: with one prefill instance the prompts queue for tens of seconds, and with one decode instance the decode pool cannot keep up, and both extremes have lower goodput than four shared servers. Only the balanced 2:2 split roughly doubles the goodput, and the best ratio depends on the mix of prompt and output lengths: long prompts and short answers need more prefill capacity, short prompts and long answers more decode capacity. Disaggregation also costs something that this model includes only as a constant: a fast interconnect for the KV cache, more complexity, and two pools to scale. It pays when long prompts and strict TPOT objectives coexist; for short prompts a shared server with chunked prefill (splitting a long prefill into pieces interleaved with decode steps) is the simpler fix.

## Use it

Our LRU cache behaves like Python's `functools.lru_cache`, which counts hits and misses the same way:

```python
from functools import lru_cache
import numpy as np

calls = []

@lru_cache(maxsize=2)
def answer(q):
    calls.append(q)
    return q.upper()

for q in ["a", "b", "a", "c", "b", "a"]:
    answer(q)
print(answer.cache_info())

mine = ExactCache(capacity=2, ttl_s=1e9)
for q in ["a", "b", "a", "c", "b", "a"]:
    if mine.get(q) is None:
        mine.put(q, q.upper())
print(f"ours: hits={mine.hits}, misses={mine.misses}")

print(np.percentile(lat, [50, 95, 99]).round(4), [round(percentile(lat, q), 4) for q in (50, 95, 99)])
```

Expected output:

```text
CacheInfo(hits=1, misses=5, maxsize=2, currsize=2)
ours: hits=1, misses=5
[1.1933 3.2093 4.8027] [1.1933, 3.2093, 4.8027]
```

With a real API, read the counts from the response instead of estimating them. With the Anthropic Python SDK, for example (optional; needs the `anthropic` package and an API key, so it does not run here):

```python
# no-run
import anthropic

client = anthropic.Anthropic()
MODEL = "<a current Claude model id>"   # look up the current id in the provider's docs
n = client.messages.count_tokens(model=MODEL, messages=[{"role": "user", "content": "Hello"}])
print(n.input_tokens)              # count before you send

r = client.messages.create(
    model=MODEL, max_tokens=1024,
    system=[{"type": "text", "text": LONG_SHARED_INSTRUCTIONS, "cache_control": {"type": "ephemeral"}}],
    messages=[{"role": "user", "content": "Classify this ticket: ..."}],
)
u = r.usage
print(u.input_tokens, u.cache_creation_input_tokens, u.cache_read_input_tokens, u.output_tokens)
```

Log these four numbers for every call, per feature and per user. They are the inputs to the calculator, and the only way to see a cache that silently stopped hitting (a timestamp in the system prompt, a reordered tool list).

## Common mistakes

- **Estimating cost from output length.** In chat and agent workloads, input usually dominates, and in loops it grows quadratically. Count both, per call, from the API's usage fields.
- **Breaking the cache prefix.** Caching matches exact prefixes. A timestamp, a random id or a reordered tool list at the start of the prompt makes every request a miss. Put stable content first and variable content last.
- **Reporting mean latency.** Users feel the tail. Track p50, p95 and p99 of TTFT and total time separately.
- **Caching per-user answers globally.** An exact or semantic cache keyed only on the question can serve one user's private answer to another. Include the user or tenant in the key, or do not cache.
- **Routing without an eval.** A router or cascade that silently sends hard queries to a weak model saves money and loses users. Measure quality per route on a golden set.

## Summary

- cost = (input · p_in + output · p_out) / 10⁶, with cache writes and reads at their own multipliers (for example 1.25× and 0.1× of the input price) and batch jobs at about half price.
- An agent that resends its history spends n·S + s·n(n+1)/2 + o·n(n−1)/2 input tokens over n steps: quadratic in n. Prompt caching bills the repeated prefix at a fraction of the price.
- Latency = TTFT (prefill, grows with input) + TPOT × (output − 1) (decode); report percentiles, and size concurrency with Little's law L = λW.
- Exact caches are safe when keyed correctly; semantic caches trade hit rate against wrong answers and must be evaluated.
- Self-hosting an open-weight model trades a per-token price for a fixed GPU cost: it needs weights (parameters × bytes) plus a KV cache that grows with concurrency, and it beats an API only at high, steady volume and utilization, or when privacy, fine-tuning or version pinning decide.
- Batching trades latency for throughput; routing and cascades trade a small risk to quality for large savings, and must be checked on an eval set.
- Goodput counts the requests per second that meet both the TTFT and TPOT objectives: throughput rises with batch size, goodput peaks and then collapses. Separating prefill and decode removes the decode stall (p95 TPOT 63 ms to 30 to 38 ms in the toy), but only a balanced split of the instances beats shared servers.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 9 ("Inference Optimization": TTFT, TPOT, percentiles, batch APIs, prompt caching) and Chapter 10 (routers, exact and semantic caching).
- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., Chun, B.-G. (2022). Orca: A Distributed Serving System for Transformer-Based Generative Models. OSDI 2022. https://www.usenix.org/conference/osdi22/presentation/yu
- Kwon, W., Li, Z., Zhuang, S., et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023. arXiv:2309.06180. https://arxiv.org/abs/2309.06180
- Gim, I., Chen, G., Lee, S., Sarda, N., Khandelwal, A., Zhong, L. (2023). Prompt Cache: Modular Attention Reuse for Low-Latency Inference. MLSys 2024. arXiv:2311.04934. https://arxiv.org/abs/2311.04934
- Chen, L., Zaharia, M., Zou, J. (2023). FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. arXiv:2305.05176. https://arxiv.org/abs/2305.05176
- Ong, I., Almahairi, A., Wu, V., et al. (2024). RouteLLM: Learning to Route LLMs with Preference Data. arXiv:2406.18665. https://arxiv.org/abs/2406.18665
- Little, J. D. C. (1961). A Proof for the Queuing Formula: L = λW. *Operations Research*, 9(3), 383–387. https://doi.org/10.1287/opre.9.3.383
- Anthropic. Prompt caching (pricing multipliers, minimum prefix length, time-to-live). https://docs.claude.com/en/docs/build-with-claude/prompt-caching
- Zhong, Y., Liu, S., Chen, J., et al. (2024). DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. *OSDI*. https://arxiv.org/abs/2401.09670

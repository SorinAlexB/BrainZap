# 14.14 LLM serving at scale

> Track: **Core** · Time: ~105 min · Prerequisites: [14.6 Model serving](../06-model-serving/README.md), [12.18 Inference optimization](../../12-llms/18-inference-optimization/README.md)
>
> You will be able to: estimate how many concurrent sequences a GPU can hold from its KV-cache budget, explain why decoding is memory-bound and prefill compute-bound, choose a batch size from a latency target, explain why continuous batching beats request-level batching and how chunked prefill and disaggregated serving protect time per token, route requests to keep prefix caches warm without overloading a replica, decide when a model needs tensor parallelism, price a million tokens, choose between the main serving frameworks, autoscale a GPU fleet on queue depth while accounting for cold starts, and benchmark a server's capacity under latency targets without coordinated omission.

**Origin.** Iteration-level scheduling, the idea behind continuous batching, was introduced by the Orca serving system ([Yu et al. 2022](#references)). PagedAttention and the vLLM server made the KV cache allocate in fixed-size blocks like virtual memory pages, which let far more sequences share one GPU ([Kwon et al. 2023](#references)).

## Why this matters

[14.6](../06-model-serving/README.md) served a model whose every request costs about the same. LLM requests do not: one answer is 5 tokens, the next is 2,000, and each token is a full pass through the network. Serve them the way you serve a classifier and the GPU sits mostly idle while users wait for someone else's long answer to finish. The difference between a naive server and a good one is often several times the throughput on the same hardware, which for a GPU fleet is the difference between a viable product and a loss. You will rarely write the scheduler yourself, but you will choose the server, size the GPUs, and set the autoscaler, and all three need this chapter's numbers.

## Intuition

**Memory, not compute, limits concurrency.** Each sequence being generated keeps the keys and values of all its previous tokens, in every layer: the KV cache ([12.18](../../12-llms/18-inference-optimization/README.md)). The weights take a fixed share of GPU memory; what is left decides how many sequences can be in flight at once, and that decides throughput.

**Request-level (static) batching** collects a batch, runs it until the *longest* answer finishes, then takes the next batch. Short answers finish early and their slots sit empty; new requests wait outside.

**Continuous batching** decides after every token: finished sequences leave, waiting requests join at once. Slots are almost always busy, and a short request is not held hostage by a long one.

```mermaid
sequenceDiagram
  participant Q as Request queue
  participant S as Scheduler
  participant G as GPU (decode step)
  loop every decode step
    S->>G: run one step for all active sequences
    G-->>S: one new token per sequence
    S->>S: remove sequences that hit end-of-text or max tokens
    Q->>S: waiting requests fill the freed slots (if KV memory allows)
  end
  Note over S,G: static batching instead waits for the whole batch to finish
```

*Continuous batching re-forms the batch after every token, so freed slots are refilled immediately.*

**Two kinds of work share one GPU.** Reading the prompt (*prefill*) processes thousands of tokens in one pass, so the GPU's arithmetic units are the bottleneck. Generating the answer (*decode*) processes one token per sequence per pass but must still read every weight from memory, so memory bandwidth is the bottleneck. Batching many decodes together is how a server turns idle arithmetic into throughput, and a long prefill dropped into the middle of those decodes is what makes everyone else's text stutter.

**A fleet scales on queue depth, slowly.** A new GPU replica must start a container, pull tens of gigabytes of weights and load them, which takes minutes. CPU-style autoscaling on utilisation reacts too late: by the time the new replica is ready the queue has grown. Scale on queue depth (or waiting time), keep warm headroom for spikes you know about, and make the weights load fast (local disk caches, pre-pulled images).

## The idea, precisely

**KV cache per token.**

```text
bytes per token = 2 (K and V) × layers × kv_heads × head_dim × bytes per value
```

With grouped-query attention, kv_heads is smaller than the number of query heads, which is why modern models have smaller caches. For a Llama-3-8B-shaped model (32 layers, 8 KV heads, head dimension 128) in 16-bit: 2 × 32 × 8 × 128 × 2 = 131,072 bytes, 128 KiB per token.

**Concurrency.** With GPU memory M, weights W and a reserve r for activations:

```text
max sequences ≈ (M (1 − r) − W) / (bytes per token × tokens per sequence)
```

Paged allocation (vLLM) reserves blocks as tokens are generated instead of the maximum length up front, so in practice the useful number of tokens per sequence is the *average* length, not the limit.

**Two latencies.** Users feel *time to first token* (TTFT: queueing plus the prefill of the prompt) and *time per output token* (TPOT: one decode step with the current batch). Bigger batches raise throughput and slightly raise TPOT; a long queue raises TTFT. Set an SLO on both.

**Prefill is compute-bound, decode is memory-bound.** A pass over `t` new tokens of a model with `P` parameters does about `2 P t` floating-point operations and reads the weights once (`P × bytes` bytes) plus the KV cache. Its *arithmetic intensity*, FLOPs per byte read, is therefore about `t` in 16-bit. The roofline model ([Williams et al. 2009](#references)) says a pass takes as long as the slower of the two:

```text
time ≈ max( bytes moved / memory bandwidth ,  FLOPs / peak FLOP rate )
```

An H100-class GPU moves about 3.35 TB/s and does about 990 dense 16-bit TFLOP/s, a ratio of about 300 FLOPs per byte. A decode pass with batch 1 has intensity 1, three hundred times too little to keep the arithmetic busy: the GPU spends the pass waiting for weights. Raising the batch to `b` multiplies the useful work per weight read by `b` for almost the same time, which is why throughput grows nearly linearly with batch size until the KV cache reads dominate or memory runs out. A 2,000-token prefill has intensity 2,000 and is compute-bound. Two derived utilisation measures follow: *MFU* (model FLOPs utilisation, achieved FLOP/s over peak) is the right gauge for prefill and training, and *MBU* (model bandwidth utilisation, achieved bytes/s over peak) for decode.

**Goodput.** Throughput counts every token; users only count tokens that arrive in time. *Goodput* is the rate (or here the fraction) of requests that meet both the TTFT and the TPOT target ([Zhong et al. 2024](#references)). A bigger batch raises throughput and TPOT together, and a scheduler that maximises throughput can push goodput down.

**Prefill interference, and two fixes.** In the simplest continuous batcher a new request's whole prompt runs in the next pass, so every running sequence waits for it: a 2,000-token prefill turns a 7 ms decode step into a 40 ms one. *Chunked prefill* splits prompts into pieces of a few hundred tokens and mixes one piece into each decode pass, so passes stay short and the arithmetic left idle by the decodes does the prefill ([Agrawal et al. 2024](#references)). *Disaggregated serving* runs prefill and decode on separate GPU pools and ships the KV cache between them over a fast link, so each pool can be sized and batched for its own bottleneck ([Zhong et al. 2024](#references); [Patel et al. 2024](#references)).

**Prefix caching.** Many requests start with the same tokens: a system prompt, a long document several users ask about, the earlier turns of a conversation. A server that keeps the KV cache of a prefix can skip its prefill on the next request that shares it (vLLM's automatic prefix caching; SGLang's RadixAttention, [Zheng et al. 2024](#references)). The saving only happens if the request lands on the replica that holds the cache, which turns load balancing into a cache-placement problem.

**Model parallelism for inference.** When the weights do not fit on one GPU, or leave too little room for the KV cache, they are split:

| Kind | What is split | Cost | Use it |
| --- | --- | --- | --- |
| Replicas (data parallel) | Nothing: each GPU or group holds a full copy | None between replicas | Scale throughput once one copy fits |
| Tensor parallel ([Shoeybi et al. 2019](#references)) | Each layer's weight matrices across `tp` GPUs | Two all-reduces of the activations per layer per pass | Inside one server with NVLink, typically `tp` of 2 to 8 |
| Pipeline parallel | Consecutive layers on different GPUs | Activations passed between stages; idle "bubbles" unless many requests are in flight | Across servers, when one node is not enough |
| Expert parallel | The experts of a mixture-of-experts model | All-to-all exchange of tokens between GPUs | Large MoE models |

A ring all-reduce of `n` bytes over `tp` GPUs sends about `2 (tp − 1) / tp × n` bytes per GPU, so tensor parallelism is cheap over NVLink (hundreds of GB/s) and expensive over PCIe or the network.

**Cost per token.** A replica of `g` GPUs at `c` dollars per GPU-hour that sustains `r` output tokens per second costs `c g / (3600 r) × 10⁶` dollars per million tokens. Every technique in this chapter acts on `r`.

**Serving frameworks (as of December 2026).**

| Server | What it is | Pick it when |
| --- | --- | --- |
| vLLM | Open-source LLM server with PagedAttention and continuous batching; OpenAI-compatible API | Default choice for open-weight LLMs on GPUs |
| SGLang | LLM server focused on fast structured and multi-call programs | Agents and heavy structured output |
| Hugging Face TGI | Text Generation Inference server | You are in the Hugging Face ecosystem |
| NVIDIA Triton Inference Server (with TensorRT-LLM) | General multi-framework server; TensorRT-LLM compiles models for NVIDIA GPUs | Maximum performance on NVIDIA hardware, many model types |
| KServe | Kubernetes custom resources for model serving, with autoscaling and canaries; runs vLLM or Triton underneath | You run Kubernetes and want a standard deployment object |
| llm-d | Kubernetes-native distributed serving built on vLLM: prefix-cache-aware routing through the Gateway API Inference Extension, disaggregated prefill and decode | A Kubernetes fleet of many vLLM replicas where routing and disaggregation matter |
| NVIDIA Dynamo | Datacenter-scale serving layer with disaggregated prefill and decode and KV-aware routing over vLLM, SGLang or TensorRT-LLM engines | Large multi-node NVIDIA deployments |
| BentoML, Ray Serve | Python-first frameworks to package and compose models into services | Pipelines of several models, custom pre- and post-processing |

## Build it

The code is in [`src/llm_fleet.py`](src/llm_fleet.py).

### Step 1: how many sequences fit

```python
import numpy as np
from llm_fleet import (arithmetic_intensity, continuous_batching, cost_per_million_tokens, kv_bytes_per_token,
                       make_prefix_requests, make_requests, make_timed_requests, max_concurrent_sequences,
                       queue_autoscale, route, simulate_server, static_batching, step_time_ms,
                       tensor_parallel_plan)

kv = kv_bytes_per_token(layers=32, kv_heads=8, head_dim=128)
print(f"{kv:,} bytes = {kv // 1024} KiB per token")
for gpu_gb in [80, 24]:
    n = max_concurrent_sequences(gpu_gb, weights_gb=16, kv_per_token=kv, tokens_per_seq=4096)
    print(f"{gpu_gb} GB GPU, 16 GB of weights, 4,096-token sequences: {n} at once")
print("same 80 GB GPU, 8-bit KV cache:",
      max_concurrent_sequences(80, 16, kv_bytes_per_token(32, 8, 128, bytes_per_value=1), 4096))
```

Expected output:

```text
131,072 bytes = 128 KiB per token
80 GB GPU, 16 GB of weights, 4,096-token sequences: 112 at once
24 GB GPU, 16 GB of weights, 4,096-token sequences: 11 at once
same 80 GB GPU, 8-bit KV cache: 224
```

The 24 GB card holds the model but only 11 long conversations: it is the wrong card for a busy chat service even though the model "fits". Halving the bytes per cached value doubles concurrency.

### Step 2: static versus continuous batching

400 requests arrive about every 6 decode steps; answer lengths average 120 tokens with a long tail. Both servers have 32 slots.

```python
requests = make_requests(400, seed=0)
lengths = np.array([n for _, n in requests])
print(f"answer length: median {np.median(lengths):.0f}, max {lengths.max()} tokens")
for name, run in [("static", static_batching), ("continuous", continuous_batching)]:
    res = run(requests, slots=32)
    lat = res.latencies(requests)
    print(f"{name:10s} GPU steps {res.steps:5d}  slot utilisation {res.utilisation(32):.2f}  "
          f"latency p50 {np.percentile(lat, 50):5.0f}  p99 {np.percentile(lat, 99):5.0f} steps")
```

Expected output:

```text
answer length: median 86, max 854 tokens
static     GPU steps  6560  slot utilisation 0.23  latency p50  2622  p99  4323 steps
continuous GPU steps  3094  slot utilisation 0.49  latency p50    86  p99   494 steps
```

With static batching every batch lasts as long as its longest answer, so three quarters of the slots idle and requests queue behind other people's long answers: the median request waits 30 times its own length. Continuous batching finishes the same work in fewer than half the GPU steps, and the median latency is close to the median answer length: almost no waiting. (Its utilisation is only 0.49 because the load needs about 16 of the 32 slots on average.)

### Step 3: autoscaling a spike with cold starts

Traffic jumps from 100 to 400 requests a minute for 20 minutes. Each replica serves 50 requests a minute; the autoscaler targets a queue of at most one minute of work. We compare replicas that take 1, 4 and 8 minutes to become ready.

```python
traffic = [100] * 10 + [400] * 20 + [100] * 10
for cold in [1, 4, 8]:
    out = queue_autoscale(traffic, per_replica=50, start=2, cold_start_min=cold)
    print(f"cold start {cold} min: worst queue {max(out['queue']):6.0f} requests, "
          f"peak replicas {max(out['ready']):2d}, replica-minutes {out['replica_minutes']}")
```

Expected output:

```text
cold start 1 min: worst queue    300 requests, peak replicas  8, replica-minutes 206
cold start 4 min: worst queue   1200 requests, peak replicas 26, replica-minutes 332
cold start 8 min: worst queue   2400 requests, peak replicas 44, replica-minutes 662
```

A slow cold start hurts twice. Users wait behind a queue that grows for the whole startup time, and the autoscaler, seeing that queue, orders far more replicas than the steady load needs (26 or 44 instead of 8), paying for them once they arrive. Faster weight loading is the cheapest fix; scheduled warm capacity before known peaks is the second.

### Step 4: the roofline of one GPU

An 8B model on an H100-class GPU (the figures above, rounded), each sequence holding 1,000 tokens of context:

```python
H100 = dict(mem_bw_gbs=3350, peak_tflops=990)
for batch in [1, 32, 128, 256]:
    ms, bound = step_time_ms(8, tokens=batch, kv_tokens=batch * 1000, kv_per_token=kv, **H100)
    print(f"decode, batch {batch:3d}: {ms:5.2f} ms per step, {batch / ms * 1000:6.0f} tokens/s, {bound}-bound")
ms, bound = step_time_ms(8, tokens=2000, kv_tokens=0, kv_per_token=kv, **H100)
print(f"prefill of a 2,000-token prompt: {ms:.1f} ms, {bound}-bound")
print("FLOPs per byte of weights:", {t: arithmetic_intensity(8, t) for t in (1, 32, 2000)})
```

Expected output:

```text
decode, batch   1:  4.82 ms per step,    208 tokens/s, memory-bound
decode, batch  32:  6.03 ms per step,   5308 tokens/s, memory-bound
decode, batch 128:  9.78 ms per step,  13082 tokens/s, memory-bound
decode, batch 256: 14.79 ms per step,  17306 tokens/s, memory-bound
prefill of a 2,000-token prompt: 32.3 ms, compute-bound
FLOPs per byte of weights: {1: 1.0, 32: 32.0, 2000: 2000.0}
```

Batch 1 reads 16 GB of weights to produce one token: 4.8 ms, 208 tokens a second. Batch 32 reads the same weights for 32 tokens and the step barely lengthens, so throughput rises 25 times. Past that the KV cache reads start to count (at batch 256 they are 33 GB, twice the weights) and each step slows: the user's TPOT is now 15 ms. The prefill line is the other regime: one pass, 32 ms, bounded by arithmetic.

### Step 5: pick the batch size from the latency targets

`simulate_server` runs continuous batching on a clock, with each pass timed by the roofline. 800 requests arrive at 20 a second with prompts of about 2,000 tokens and answers of about 150. The targets are a TTFT under 2 s and a TPOT under 15 ms.

```python
step = lambda new, kv_tokens: step_time_ms(8, new, kv_tokens, kv, **H100)[0]
reqs = make_timed_requests(800, rate_per_s=20, seed=0, mean_prompt=2000)
print("max batch   tokens/s   TTFT p50/p99 ms   TPOT p50/p99 ms   goodput")
for max_batch in [8, 32, 128]:
    s = simulate_server(reqs, max_batch, step)
    t50, t99 = np.percentile(s.ttft, [50, 99]); p50, p99 = np.percentile(s.tpot, [50, 99])
    print(f"{max_batch:9d} {s.throughput():10.0f} {t50:9.0f} /{t99:6.0f} {p50:9.1f} /{p99:5.1f} {s.goodput(2000, 15):9.2f}")
```

Expected output:

```text
max batch   tokens/s   TTFT p50/p99 ms   TPOT p50/p99 ms   goodput
        8       1140     28073 / 61362       6.4 / 12.6      0.04
       32       2305      1621 /  7193      12.6 / 25.3      0.49
      128       2613        70 /   484      18.9 / 77.2      0.32
```

A batch of 8 decodes quickly but cannot keep up with arrivals: the queue grows and the median request waits 28 s for its first token. A batch of 128 empties the queue, yet goodput falls, because every admitted prompt is prefilled inside a decode pass and the running sequences stall behind it: the p99 TPOT is 77 ms. No batch size meets both targets with this scheduler. The next step changes the scheduler.

### Step 6: chunked prefill and disaggregation

Same requests, batch 128. `chunked` caps prompt work at 512 tokens per pass; `disagg` prefills on a second GPU and needs 5 ms to move each KV cache.

```python
print("policy     tokens/s   TTFT p50/p99 ms   TPOT p50/p99 ms   goodput")
for mode in ["stall", "chunked", "disagg"]:
    s = simulate_server(reqs, 128, step, mode=mode, chunk=512, transfer_ms=5)
    t50, t99 = np.percentile(s.ttft, [50, 99]); p50, p99 = np.percentile(s.tpot, [50, 99])
    print(f"{mode:8s} {s.throughput():10.0f} {t50:9.0f} /{t99:6.0f} {p50:9.1f} /{p99:5.1f} {s.goodput(2000, 15):9.2f}")
```

Expected output:

```text
policy     tokens/s   TTFT p50/p99 ms   TPOT p50/p99 ms   goodput
stall          2613        70 /   484      18.9 / 77.2      0.32
chunked        2683        70 /   395       7.8 /  8.8      1.00
disagg         2691        56 /   352       6.5 /  9.8      1.00
```

Chunking alone takes goodput from 0.32 to 1.00 on the same GPU: no pass is ever longer than 512 prompt tokens plus the decodes, so the p99 TPOT drops from 77 ms to 9. Disaggregation gives the best TTFT and the smoothest decoding, but it spends a second GPU to do so; in a real fleet the prefill and decode pools are sized separately (often more decode GPUs than prefill GPUs), which is where its advantage grows.

```mermaid
flowchart LR
  subgraph client [Clients]
    U[App or user]:::client
  end
  subgraph edge [Gateway]
    G[API gateway: auth, quotas, model routing]:::service
    R[Router: prefix-aware, load-bounded]:::service
  end
  subgraph pool [GPU pools]
    P[Prefill workers: compute-bound]:::infra
    D[Decode workers: memory-bound, large batches]:::infra
  end
  KV[(KV cache transfer over NVLink or RDMA)]:::data
  O[Metrics: queue depth, TTFT, TPOT, cache hit rate]:::note
  U -->|"request with model name"| G
  G -->|"validated request"| R
  R -->|"prompt to the replica that holds its prefix"| P
  P -->|"KV cache of the prompt"| KV
  KV -->|"resume generation"| D
  D -->|"streamed tokens"| U
  G -.->|"over quota: 429, retry later"| U
  D -.->|"exports"| O
  O -.->|"scale on queue depth"| pool
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*A production LLM stack: the gateway enforces quotas and picks the model, the router picks the replica that holds the prompt's prefix, and prefill and decode run on pools sized for their own bottlenecks.*

### Step 7: route for the prefix cache, but bound the load

5,000 requests share 200 prefixes with Zipf-like popularity. Eight replicas each cache 20 prefixes.

```python
prefixes = make_prefix_requests(5000, n_prefixes=200, seed=0)
for policy in ["round_robin", "affinity", "bounded"]:
    r = route(prefixes, replicas=8, capacity=20, policy=policy)
    print(f"{policy:11s} prefix-cache hit rate {r['hit_rate']:.2f}, busiest replica {r['imbalance']:.2f}x the mean")
```

Expected output:

```text
round_robin prefix-cache hit rate 0.62, busiest replica 1.00x the mean
affinity    prefix-cache hit rate 0.95, busiest replica 2.53x the mean
bounded     prefix-cache hit rate 0.90, busiest replica 1.25x the mean
```

Round robin spreads load perfectly but scatters every popular prefix over all eight caches, so each replica must keep all of them and evicts often. Pure affinity sends each prefix to one replica: almost every request hits, but the replica that owns the most popular prefix gets 2.5 times its share and becomes the bottleneck. Bounding the load (send to the affinity replica unless it is more than 25% above the mean, then to the least loaded) keeps most of the hit rate and caps the imbalance. Production routers do the same with richer signals: the queue length and KV-cache usage each replica reports.

### Step 8: when one GPU is not enough, and what a token costs

A 70B model in 16-bit (80 layers, hidden size 8,192) on 80 GB GPUs, decoding a batch of 32:

```python
print("TP  weights/GPU  KV room/GPU   all-reduce per step (NVLink | PCIe)")
for tp in [1, 2, 4, 8]:
    nv = tensor_parallel_plan(70, tp, gpu_gb=80, layers=80, hidden=8192, batch=32, link_gbs=900)
    pc = tensor_parallel_plan(70, tp, gpu_gb=80, layers=80, hidden=8192, batch=32, link_gbs=64)
    print(f"{tp:2d} {nv['weights_gb']:9.1f} GB {nv['kv_room_gb']:9.1f} GB   {nv['comm_ms']:6.3f} ms | {pc['comm_ms']:6.3f} ms"
          + ("" if nv["fits"] else "   (does not fit)"))
for rate in [17306, 5308, 1572]:
    print(f"{rate:6d} tokens/s on one $3/hour GPU: ${cost_per_million_tokens(3.0, 1, rate):.2f} per million tokens")
```

Expected output:

```text
TP  weights/GPU  KV room/GPU   all-reduce per step (NVLink | PCIe)
 1     140.0 GB     -68.0 GB    0.000 ms |  0.000 ms   (does not fit)
 2      70.0 GB       2.0 GB    0.093 ms |  1.311 ms
 4      35.0 GB      37.0 GB    0.140 ms |  1.966 ms
 8      17.5 GB      54.5 GB    0.163 ms |  2.294 ms
 17306 tokens/s on one $3/hour GPU: $0.05 per million tokens
  5308 tokens/s on one $3/hour GPU: $0.16 per million tokens
  1572 tokens/s on one $3/hour GPU: $0.53 per million tokens
```

Two GPUs hold the weights but leave 2 GB for the KV cache, which is almost no concurrency; four is the smallest useful split. Over NVLink the all-reduces add a fraction of a millisecond to each step; over PCIe they add about 2 ms, a large share of a 10 to 15 ms decode step, which is why tensor parallelism stays inside one NVLink-connected server and pipeline parallelism is used between servers. The cost lines use the throughputs from Step 4: the same GPU-hour costs ten times more per token at batch 8 than at batch 256 (illustrative price; real rates vary by provider and contract).

### Step 9: benchmark the server, and do not fool yourself

Every number so far came from a model. On real hardware you measure, and the way you measure decides what you see. A serving benchmark answers one question: **what is the highest request rate at which the server still meets its latency targets?** To answer it, replay realistic traffic (your own prompt and answer length distributions, not a fixed 128-in, 128-out) at a series of rates, let each run reach a steady state, and read goodput, not just tokens per second. The function below does this with the simulator from Step 5, using chunked prefill.

```python
from llm_fleet import capacity_under_slo, load_sweep, stall_latencies

rows = load_sweep([10, 20, 30, 40, 50, 60], n=800, max_batch=128, step=step, slo_ttft=2000, slo_tpot=15,
                  mode="chunked", mean_prompt=2000)
print(" rate/s   tokens/s   TTFT p50/p99 ms   TPOT p99 ms   goodput")
for r in rows:
    print(f"{r['rate']:7.0f} {r['tokens_per_s']:10.0f} {r['ttft_p50']:9.0f} /{r['ttft_p99']:6.0f} {r['tpot_p99']:12.1f} {r['goodput']:9.2f}")
print("capacity at 99% goodput:", capacity_under_slo(rows), "requests/s")

for loop in ("open", "closed"):
    lat = stall_latencies(rate_per_s=50, duration_s=60, service_ms=10, stall_at_s=30, stall_s=2, closed_loop=loop == "closed")
    print(f"{loop:>6} loop: {len(lat):5d} requests, p50 {np.percentile(lat, 50):5.0f} ms, p99 {np.percentile(lat, 99):6.0f} ms, max {lat.max():5.0f} ms")
```

Expected output:

```text
 rate/s   tokens/s   TTFT p50/p99 ms   TPOT p99 ms   goodput
     10       1407        40 /   257          8.4      1.00
     20       2683        72 /   401          8.8      1.00
     30       3670       540 /  1683          9.1      1.00
     40       3836      3155 /  6938          9.1      0.34
     50       3847      5502 / 10985          9.1      0.16
     60       3854      7066 / 13689          9.1      0.06
capacity at 99% goodput: 30 requests/s
  open loop:  3000 requests, p50    10 ms, p99   1710 ms, max  2010 ms
closed loop:  2901 requests, p50    10 ms, p99     10 ms, max  2010 ms
```

Throughput climbs until about 30 requests a second and then flattens near 3,850 tokens a second: the server is saturated, and extra requests only queue. A throughput-only benchmark would call 60 requests a second fine, since it gives the highest number; in fact 94 percent of those users miss the 2 s TTFT target. The capacity to plan with is 30 requests a second per replica, the last rate that keeps 99 percent goodput, and the fleet size follows from your peak traffic divided by it, plus headroom.

The second experiment shows the most common benchmarking error, **coordinated omission** (a term from Gil Tene's talks on latency measurement). The server freezes for 2 s once in a minute, for example during a garbage collection or a KV cache swap. An open-loop generator keeps sending at 50 a second, as real users would, and records the 100 requests that pile up during the freeze: the p99 is 1.7 s. A closed-loop generator (one client waiting for each answer before it sends the next) sends nothing during the freeze, records one slow request, and reports a p99 of 10 ms. Both ran against the same server. Benchmark with open-loop arrivals at a fixed rate, or a constant-concurrency tool that corrects for the requests it failed to send.

Tools do this for you, and their reports map onto this chapter's metrics: `vllm bench serve` replays datasets against any OpenAI-compatible endpoint at a chosen request rate and reports TTFT, TPOT, inter-token latency and goodput percentiles; NVIDIA's AIPerf (the successor to GenAI-Perf) does the same for many servers (as of December 2026). Three rules apply to any of them: warm the server up first (CUDA graphs, compiled kernels and the prefix cache all start cold), keep the client on a different machine from the server so it is not competing for the same CPU, and check output quality on the same run, because a faster configuration that changed the quantisation or the sampling may also have changed the answers.

**Pipeline parallelism for inference.** When a model does not fit on one NVLink server, you can place consecutive layers on different servers. In training the bubble is filled with micro-batches; in serving it is filled with the many requests in flight, so pipeline stages stay busy under load, at the cost of one extra network hop per stage on each step. vLLM and SGLang combine tensor parallelism inside a node with pipeline parallelism across nodes for the largest models; the trade-offs are the same as in [14.5](../05-distributed-training/README.md).

## Use it

Serving an open model with vLLM gives you continuous batching, paged KV cache and an OpenAI-compatible endpoint in one command. Optional: needs a GPU and downloads weights.

```bash
# no-run
pip install vllm
vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 8192 --gpu-memory-utilization 0.90 --kv-cache-dtype fp8
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "meta-llama/Llama-3.1-8B-Instruct", "messages": [{"role": "user", "content": "Hi"}]}'
```

On Kubernetes, KServe wraps the same server in an `InferenceService` resource; autoscale it on a queue metric (for example the number of waiting requests that vLLM exports to Prometheus) rather than CPU.

## Common mistakes

- **Benchmarking with a closed loop, or reading only throughput.** A closed-loop client sends nothing while the server stalls and so hides the stall (coordinated omission); throughput keeps rising past the point where users miss their targets. Sweep open-loop rates and plan on goodput.
- **Sizing a GPU by whether the weights fit.** The KV cache decides concurrency; compute it for your average sequence length and target load.
- **Autoscaling GPU replicas on CPU or GPU utilisation.** GPU utilisation can read high at low throughput and tells you nothing about waiting users. Scale on queue length or waiting time.
- **Ignoring cold starts.** A replica that needs 8 minutes to load weights cannot absorb a spike. Cache weights on local disk, pre-pull images, keep warm headroom.
- **Measuring only throughput.** Track TTFT and TPOT percentiles separately; a large batch can raise throughput while making every reply type more slowly.
- **Mixing long prefills into decode passes without chunking.** TPOT then spikes every time a long prompt arrives. Turn on chunked prefill, or separate prefill from decode once the fleet is large.
- **Load-balancing an LLM fleet round robin.** It scatters shared prefixes over every replica's cache. Route by prefix, with a load bound so one popular prefix cannot overload a replica.
- **Stretching tensor parallelism across PCIe or the network.** Two all-reduces per layer per step need NVLink-class bandwidth; across nodes use pipeline parallelism or more replicas.
- **Setting the maximum context far above real use.** Servers that reserve memory for the maximum length waste most of it; use paged allocation and a realistic limit.

## Summary

- Benchmark by sweeping open-loop request rates with your own traffic, after warm-up, and take as capacity the highest rate that keeps the goodput target; throughput alone and closed-loop latency both mislead.
- KV cache per token = 2 × layers × kv_heads × head_dim × bytes; free memory / (that × tokens per sequence) is your concurrency.
- Continuous batching refills slots after every token; static batching waits for the longest answer, wasting slots and making short requests wait.
- Users feel TTFT and TPOT; set SLOs on both.
- vLLM is the default open LLM server; Triton with TensorRT-LLM for peak NVIDIA performance; KServe to run either on Kubernetes; BentoML or Ray Serve for multi-model Python pipelines.
- Decode is memory-bound (arithmetic intensity about the batch size), prefill compute-bound; batching is what turns idle arithmetic into throughput, until KV reads and TPOT targets stop it.
- Optimise goodput, not throughput; chunked prefill or disaggregated prefill and decode keep long prompts from stalling everyone's tokens.
- Prefix caching saves prefill only where the request lands; route by prefix with a load bound.
- Tensor parallelism inside an NVLink server when one copy does not fit or leaves no KV room; pipeline or more replicas across servers.
- Cost per million tokens = GPU-hour price × GPUs / (3,600 × tokens/s) × 10⁶.
- Autoscale on queue depth and shorten cold starts; slow starts cause both long queues and overshoot.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., & Chun, B.-G. (2022). Orca: A distributed serving system for transformer-based generative models. *OSDI 2022*. https://www.usenix.org/conference/osdi22/presentation/yu
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention. *SOSP 2023*. arXiv:2309.06180. https://arxiv.org/abs/2309.06180
- Ainslie, J., et al. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. *EMNLP 2023*. arXiv:2305.13245. https://arxiv.org/abs/2305.13245
- Williams, S., Waterman, A., & Patterson, D. (2009). Roofline: An insightful visual performance model for multicore architectures. *Communications of the ACM*, 52(4), 65–76. https://doi.org/10.1145/1498765.1498785
- Agrawal, A., Kedia, N., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B., Tumanov, A., & Ramjee, R. (2024). Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve. *OSDI 2024*. arXiv:2403.02310. https://arxiv.org/abs/2403.02310
- Zhong, Y., Liu, S., Chen, J., Hu, J., Zhu, Y., Liu, X., Jin, X., & Zhang, H. (2024). DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. *OSDI 2024*. arXiv:2401.09670. https://arxiv.org/abs/2401.09670
- Patel, P., Choukse, E., Zhang, C., Shah, A., Goiri, Í., Maleki, S., & Bianchini, R. (2024). Splitwise: Efficient generative LLM inference using phase splitting. *ISCA 2024*. arXiv:2311.18677. https://arxiv.org/abs/2311.18677
- Zheng, L., Yin, L., Xie, Z., et al. (2024). SGLang: Efficient execution of structured language model programs. *NeurIPS 2024*. arXiv:2312.07104. https://arxiv.org/abs/2312.07104
- Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., & Catanzaro, B. (2019). Megatron-LM: Training multi-billion parameter language models using model parallelism. arXiv:1909.08053. https://arxiv.org/abs/1909.08053
- Huyen, C. (2025). *AI Engineering: Building Applications with Foundation Models*. O'Reilly. Chapter 9 (inference optimization) and chapter 10 (gateways, routers and caches). https://www.oreilly.com/library/view/ai-engineering/9781098166298/
- vLLM documentation: `vllm bench serve`. https://docs.vllm.ai/en/stable/benchmarking/cli/
- NVIDIA. AIPerf documentation, including migration from GenAI-Perf. https://docs.nvidia.com/aiperf/getting-started/migrating-from-gen-ai-perf
- Tene, G. (2015). How NOT to measure latency. Talk at Strange Loop 2015 (coordinated omission).
- Wu, F. *Distributed AI Systems*. Packt. Chapters 6 (distributed inference and vLLM) and 9 (a production serving stack on Kubernetes with a gateway, vLLM, SGLang and llm-d); code at https://github.com/PacktPublishing/Distributed-AI-Systems
- llm-d documentation. https://llm-d.ai/
- NVIDIA Dynamo. https://github.com/ai-dynamo/dynamo
- vLLM documentation. https://docs.vllm.ai/
- KServe documentation. https://kserve.github.io/website/
- NVIDIA. *Triton Inference Server* and *TensorRT-LLM*. https://github.com/triton-inference-server/server

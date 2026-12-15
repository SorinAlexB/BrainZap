# 14.14 LLM serving at scale

> Track: **Core** · Time: ~70 min · Prerequisites: [14.6 Model serving](../06-model-serving/README.md), [12.18 Inference optimization](../../12-llms/18-inference-optimization/README.md)
>
> You will be able to: estimate how many concurrent sequences a GPU can hold from its KV-cache budget, explain why continuous batching beats request-level batching for LLMs, choose between the main serving frameworks, and autoscale a GPU fleet on queue depth while accounting for cold starts.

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

**Serving frameworks (as of December 2026).**

| Server | What it is | Pick it when |
| --- | --- | --- |
| vLLM | Open-source LLM server with PagedAttention and continuous batching; OpenAI-compatible API | Default choice for open-weight LLMs on GPUs |
| SGLang | LLM server focused on fast structured and multi-call programs | Agents and heavy structured output |
| Hugging Face TGI | Text Generation Inference server | You are in the Hugging Face ecosystem |
| NVIDIA Triton Inference Server (with TensorRT-LLM) | General multi-framework server; TensorRT-LLM compiles models for NVIDIA GPUs | Maximum performance on NVIDIA hardware, many model types |
| KServe | Kubernetes custom resources for model serving, with autoscaling and canaries; runs vLLM or Triton underneath | You run Kubernetes and want a standard deployment object |
| BentoML, Ray Serve | Python-first frameworks to package and compose models into services | Pipelines of several models, custom pre- and post-processing |

## Build it

The code is in [`src/llm_fleet.py`](src/llm_fleet.py).

### Step 1: how many sequences fit

```python
import numpy as np
from llm_fleet import (continuous_batching, kv_bytes_per_token, make_requests, max_concurrent_sequences,
                       queue_autoscale, static_batching)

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

- **Sizing a GPU by whether the weights fit.** The KV cache decides concurrency; compute it for your average sequence length and target load.
- **Autoscaling GPU replicas on CPU or GPU utilisation.** GPU utilisation can read high at low throughput and tells you nothing about waiting users. Scale on queue length or waiting time.
- **Ignoring cold starts.** A replica that needs 8 minutes to load weights cannot absorb a spike. Cache weights on local disk, pre-pull images, keep warm headroom.
- **Measuring only throughput.** Track TTFT and TPOT percentiles separately; a large batch can raise throughput while making every reply type more slowly.
- **Setting the maximum context far above real use.** Servers that reserve memory for the maximum length waste most of it; use paged allocation and a realistic limit.

## Summary

- KV cache per token = 2 × layers × kv_heads × head_dim × bytes; free memory / (that × tokens per sequence) is your concurrency.
- Continuous batching refills slots after every token; static batching waits for the longest answer, wasting slots and making short requests wait.
- Users feel TTFT and TPOT; set SLOs on both.
- vLLM is the default open LLM server; Triton with TensorRT-LLM for peak NVIDIA performance; KServe to run either on Kubernetes; BentoML or Ray Serve for multi-model Python pipelines.
- Autoscale on queue depth and shorten cold starts; slow starts cause both long queues and overshoot.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., & Chun, B.-G. (2022). Orca: A distributed serving system for transformer-based generative models. *OSDI 2022*. https://www.usenix.org/conference/osdi22/presentation/yu
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention. *SOSP 2023*. arXiv:2309.06180. https://arxiv.org/abs/2309.06180
- Ainslie, J., et al. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. *EMNLP 2023*. arXiv:2305.13245. https://arxiv.org/abs/2305.13245
- vLLM documentation. https://docs.vllm.ai/
- KServe documentation. https://kserve.github.io/website/
- NVIDIA. *Triton Inference Server* and *TensorRT-LLM*. https://github.com/triton-inference-server/server

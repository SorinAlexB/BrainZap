# 14.6 Model serving

> Track: **Core** · Time: ~90 min · Prerequisites: [14.2 Data and model versioning](../02-data-and-model-versioning/README.md), [6.1 What is learning](../../06-classical-ml/01-what-is-learning/README.md), [3.5 Common distributions](../../03-probability-and-statistics/05-common-distributions/README.md) (the Poisson and exponential distributions)
>
> You will be able to: choose between batch and online serving, put a trained model behind a validated JSON HTTP endpoint, measure latency as percentiles instead of averages, explain why the tail dominates at scale, use dynamic batching and queueing arithmetic to trade latency for throughput, and apply the autoscaler rule (desired = ceil(current x observed / target), tolerance, bounds, stabilisation window) to a simulated day of traffic.

**Origin.** General-purpose serving systems for ML models became common in the late 2010s, for example TensorFlow Serving ([Olston et al. 2017](#references)) and Clipper ([Crankshaw et al. 2017](#references)), which introduced adaptive batching under a latency objective. The case that tail latency, not average latency, governs large services was made by [Dean and Barroso (2013)](#references). The queueing results used here are classical: Little's law ([Little 1961](#references)) and the M/M/1 queue ([Kleinrock 1975](#references)).

## Why this matters

A payments company wants its fraud model to score each card transaction during checkout. The product team gives the model 50 ms. In a notebook the model takes 2 ms per row, so there seems to be plenty of room. In production, at 800 requests per second, the queue grows without bound and within seconds nearly every checkout times out. Nothing is wrong with the model: requests queue up behind each other because the server does one prediction at a time and the fixed cost per call is paid 800 times a second. Serving is where a model meets queueing, networking and bad input, and the skills that matter are measuring the right latency number and knowing which knob moves it.

## Intuition

There are three ways to deliver predictions:

| Mode | When predictions are made | Typical latency need | Example |
| --- | --- | --- | --- |
| **Batch (offline)** | on a schedule, for all rows, stored in a table | hours | nightly churn scores for every customer |
| **Online (request/response)** | when a request arrives | milliseconds | fraud check during checkout, search ranking |
| **Streaming** | when an event arrives on a stream | seconds | update a user's feed features after each click |

Batch serving is the simplest and should be the default when the set of inputs is known in advance: you get the throughput of big batches and no latency target. Online serving is needed when the input exists only at request time. This chapter builds online serving.

An online prediction service does the same few things for every request:

```mermaid
flowchart LR
  C[Client] -->|POST /predict JSON| LB[Load balancer]
  LB --> S1[Server replica 1]
  LB --> S2[Server replica 2]
  S1 --> V
  subgraph inside [Inside one replica]
    V[Parse and validate] --> Q[Queue / batcher] --> M[Model.predict] --> R[Serialize response]
  end
  M -.->|loaded at start-up| REG[(Model registry: Production version)]
```

Think of the batcher as a bus. Sending every passenger in their own car (batch size 1) has no waiting at the stop, but the road jams when traffic is heavy because each car pays the full cost of a trip. A bus waits a short time for passengers, then carries many for little more than the cost of one trip. The bus's maximum wait is a latency cost you choose; what you buy with it is throughput.

## The idea, precisely

**Latency and throughput.** Latency is the time from request sent to response received, for one request. Throughput is the number of requests completed per second. They are different axes: a system can have high throughput and terrible latency.

**Percentiles.** Report latency as percentiles of its distribution, not as the mean. The p-th percentile is the value below which p% of requests fall. With sorted values x₍₀₎ ≤ ... ≤ x₍ₙ₋₁₎, this chapter (like NumPy's default, Hyndman and Fan's type 7, [Hyndman and Fan 1996](#references)) uses the position h = (n − 1)·p/100 and interpolates linearly between x₍⌊h⌋₎ and x₍⌈h⌉₎. The mean hides the slow requests that users notice; p50 is the typical request, and p99 is the one-in-a-hundred request.

**Why the tail dominates.** If one page load calls n services in parallel and waits for all of them, it is slow whenever any call is slow. With each call slow with probability p, independently,

```text
P(page is slow) = 1 − (1 − p)ⁿ
```

A server that is slow on 1% of calls makes 1 − 0.99¹⁰⁰ ≈ 63% of 100-way fan-out pages slow. Your p99 is your users' typical experience ([Dean and Barroso 2013](#references)).

**Little's law.** In any stable system, the average number of requests inside, L, equals the arrival rate λ times the average time each spends inside, W:

```text
L = λ · W
```

At λ = 800 requests/s and W = 10 ms, on average 8 requests are in flight. It holds for any arrival pattern and any service order ([Little 1961](#references)); it is how you size thread pools and concurrency limits.

**Queueing near capacity.** A single worker that serves requests at rate μ is busy a fraction ρ = λ/μ of the time (the utilisation). For the textbook M/M/1 queue (Poisson arrivals, exponential service times) the mean time in the system is

```text
W = 1 / (μ − λ) = (1/μ) · 1 / (1 − ρ)
```

At 50% utilisation requests take twice the service time, at 90% ten times, and at ρ ≥ 1 the queue grows without bound ([Kleinrock 1975](#references)). Real servers are not exactly M/M/1, but the shape, a wall as ρ → 1, is universal. Keep production utilisation well below 1.

**Batching cost model.** (Latency metrics and batching are treated at length in [Huyen 2025](#references); [Treveil et al. 2020](#references) cover deployment patterns.) Most model calls have a fixed cost a (Python dispatch, a kernel launch, a network hop to an accelerator) plus a cost b per row. A batch of n rows takes a + b·n, so

```text
throughput(n) = n / (a + b·n)  →  1/b as n grows
```

With a = 2 ms and b = 0.1 ms, single requests give at most 476 requests/s, while batches of 32 give about 6,150. **Dynamic batching** forms batches from requests that arrive close together: send a batch when it has `max_batch_size` requests or when its oldest request has waited `max_wait`, whichever comes first.

**Autoscaling.** A fixed number of replicas is either too many at night or too few at the peak. An **autoscaler** changes the replica count from a measured signal. Kubernetes' Horizontal Pod Autoscaler (HPA) computes, every sync period (15 seconds by default), a desired count from the current count and one metric:

```text
desired = ceil( current · observed / target )
```

If the replicas are at 90% utilisation and the target is 60%, the count is multiplied by 1.5. Four details keep it from thrashing ([Kubernetes documentation](#references)). A **tolerance** of 10% by default: if observed/target is within 10% of 1, nothing happens. A **minimum and maximum** replica count bound the result. Scaling up acts at once, but scaling down uses a **stabilisation window** (five minutes by default): the autoscaler remembers the recommendations of the window and scales down only to the highest of them, so a brief lull does not remove capacity that the next burst needs. And a new replica takes time to start (image pull, model load, warm-up), which is why a rule that reacts only after load arrives is always late and a model that loads slowly needs more headroom. Utilisation is usually CPU; for a model server a queue length or request latency is often a better signal, because a server can be saturated while its CPU number looks fine.

## Build it

The code is in [`src/serving.py`](src/serving.py).

### Step 1: package a model with its metadata

A deployable model is the fitted object plus what the server needs to know about it: version, expected feature count, and the feature names in order.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
Xtr, Xte, ytr, yte = train_test_split(data.data, data.target, test_size=0.3, random_state=0,
                                      stratify=data.target)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
metadata = {"name": "tumour-clf", "version": 2, "n_features": Xtr.shape[1],
            "features": list(data.feature_names[:3]) + ["..."]}
print(metadata["n_features"], round(model.score(Xte, yte), 4))
```

Expected output:

```text
30 0.9591
```

The scaler is inside the pipeline on purpose: if preprocessing lived in the client, every client would have to reimplement it exactly, and any mismatch is **training-serving skew**, the model seeing differently prepared inputs in production than in training.

### Step 2: percentiles from scratch

```python
from serving import percentile

lat_ms = [12, 11, 13, 12, 14, 11, 12, 250, 13, 12]
print("mean", np.mean(lat_ms), "| p50", percentile(lat_ms, 50),
      "| p90", round(percentile(lat_ms, 90), 2), "| p99", round(percentile(lat_ms, 99), 2))
print(all(np.isclose(percentile(lat_ms, q), np.percentile(lat_ms, q)) for q in range(101)))
```

Expected output:

```text
mean 36.0 | p50 12.0 | p90 37.6 | p99 228.76
True
```

One slow request triples the mean, yet no request took 36 ms; the mean describes nobody. The median says "typical is 12 ms" and p99 exposes the outlier.

### Step 3: serve it over HTTP

`ModelServer` uses only `http.server` from the standard library. It listens on port 0, which asks the operating system for any free port.

```python
import json
import urllib.error
import urllib.request

from serving import ModelServer


def predict_proba1(X):
    return model.predict_proba(X)[:, 1].round(4)


server = ModelServer(predict_proba1, n_features=30, metadata=metadata).start()


def call(path, body=None):
    req = urllib.request.Request(server.url + path, method="POST" if body is not None else "GET",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


print(call("/health"))
print(call("/predict", {"instances": Xte[:3].tolist()}))
```

Expected output:

```text
(200, {'status': 'ok'})
(200, {'predictions': [0.0, 0.8722, 0.0006], 'model_version': 2})
```

The response carries the model version, so every logged prediction can be traced to an entry in the registry of chapter [14.2](../02-data-and-model-versioning/README.md).

### Step 4: reject bad input loudly

A model happily returns a number for garbage. The server must refuse it before the model sees it, with a 400 status (the client's fault) and a message that says what is wrong.

```python
bad = [{"rows": [[1, 2]]},
       {"instances": [[1.0] * 29]},
       {"instances": [[1.0] * 29 + ["7"]]},
       {"instances": [[float("nan")] * 30]}]
for body in bad:
    print(call("/predict", body))
print(server.counts)
```

Expected output:

```text
(400, {'error': 'body must be a JSON object with key "instances"'})
(400, {'error': 'instance 0 must be a list of 30 numbers'})
(400, {'error': 'instance 0 contains a non-number'})
(400, {'error': 'NaN or infinite values are not allowed'})
{'ok': 1, 'bad_request': 4, 'error': 0}
```

`json.dumps` writes NaN as the bare token `NaN`, which Python's parser accepts but strict JSON forbids, so the server checks for it explicitly.

### Step 5: measure latency under load

Send 400 requests from 8 client threads and summarise the time the server spent on each. Timings depend on your machine, so the printed numbers will vary; the structure will not.

```python
from concurrent.futures import ThreadPoolExecutor

from serving import latency_summary

rows = Xte.tolist()
with ThreadPoolExecutor(max_workers=8) as pool:
    statuses = list(pool.map(lambda i: call("/predict", {"instances": [rows[i % len(rows)]]})[0],
                             range(400)))
s = latency_summary(server.latencies[1:])           # skip the request from Step 3
print("all 200:", set(statuses) == {200}, "| requests:", s["n"])
print("p50 <= p95 <= p99 <= max:", s["p50"] <= s["p95"] <= s["p99"] <= s["max"])
print({k: f"{v * 1000:.2f} ms" for k, v in s.items() if k != "n"})   # varies by machine
server.stop()
```

Expected output (the last line varies):

```text
all 200: True | requests: 400
p50 <= p95 <= p99 <= max: True
{'mean': '0.72 ms', 'p50': '0.62 ms', 'p95': '1.33 ms', 'p99': '2.48 ms', 'max': '4.37 ms'}
```

Even with nothing else running, p99 is several times p50: thread scheduling, Python's garbage collector and the global interpreter lock all add occasional delays. In production you would measure at the client as well, because the network and the load balancer add their own tail.

### Step 6: the tail at fan-out

```python
from serving import fanout_slow_prob

for n in (1, 10, 100):
    print(f"fan-out {n:>3}: P(page slow) = {fanout_slow_prob(0.01, n):.3f}")
```

Expected output:

```text
fan-out   1: P(page slow) = 0.010
fan-out  10: P(page slow) = 0.096
fan-out 100: P(page slow) = 0.634
```

### Step 7: dynamic batching, simulated

Timings in a real process vary, so first study batching with a deterministic simulation. Requests arrive as a Poisson process at 800 per second for 5 seconds (exponential gaps, chapter [3.5](../../03-probability-and-statistics/05-common-distributions/README.md)). The model costs 2 ms per call plus 0.1 ms per row.

```python
from serving import simulate_batching

rng = np.random.default_rng(0)
arrivals = np.cumsum(rng.exponential(1 / 800, size=4000))
print(f"{'max_batch':>9} {'max_wait':>8} {'mean':>8} {'p50':>8} {'p99':>8} {'avg batch':>9}")
for max_batch, max_wait in [(1, 0.0), (32, 0.0), (32, 0.001), (32, 0.005)]:
    lat, sizes = simulate_batching(arrivals, max_batch, max_wait, setup=0.002, per_item=0.0001)
    print(f"{max_batch:>9} {max_wait * 1000:>6.0f}ms {lat.mean() * 1000:>6.1f}ms "
          f"{np.percentile(lat, 50) * 1000:>6.1f}ms {np.percentile(lat, 99) * 1000:>6.1f}ms "
          f"{np.mean(sizes):>9.1f}")
```

Expected output:

```text
max_batch max_wait     mean      p50      p99 avg batch
        1      0ms 1648.2ms 1671.3ms 3263.6ms       1.0
       32      0ms    3.3ms    3.3ms    4.6ms       1.9
       32      1ms    3.4ms    3.2ms    4.6ms       2.1
       32      5ms    5.6ms    5.8ms    7.9ms       5.0
```

Read the table row by row:

- **No batching.** Capacity is 1/2.1 ms ≈ 476 requests/s, below the 800/s arriving. Utilisation is above 1, the queue grows for the whole 5 seconds, and latency is measured in seconds.
- **Batch whatever is waiting (max_wait 0).** While the worker is busy, new requests pile up and the next call takes all of them. Batches of 1.9 on average are enough to bring capacity above the load, and latency drops by a factor of about 500. This "opportunistic" batching costs nothing in latency, which is why it is the first thing to try.
- **Wait 1 ms or 5 ms for company.** Batches grow, so there are fewer model calls, but every request now pays part of the wait: the mean rises and p99 does not improve. With one worker, opportunistic batching already captures most of the gain. Waiting pays when the number of calls is itself the cost (an expensive accelerator shared by several models) or when several idle workers would otherwise each grab a tiny batch. Exercise 3 picks the wait that minimises calls subject to a p99 target.

### Step 8: dynamic batching, for real

`DynamicBatcher` runs the same policy on a background thread. Fire 256 single-row requests from 32 threads at once and check that batching changed the grouping but not a single prediction.

```python
from serving import DynamicBatcher

batcher = DynamicBatcher(predict_proba1, max_batch_size=32, max_wait_s=0.002)
with ThreadPoolExecutor(max_workers=32) as pool:
    futures = list(pool.map(lambda i: batcher.submit(Xte[i % len(Xte)]), range(256)))
batched = np.array([f.result(timeout=5) for f in futures])
direct = predict_proba1(Xte[np.arange(256) % len(Xte)])
batcher.close()
print("identical predictions:", np.array_equal(batched, direct))
print("requests:", sum(batcher.batch_sizes), "| batches > 1 row:", max(batcher.batch_sizes) > 1)
```

Expected output:

```text
identical predictions: True
requests: 256 | batches > 1 row: True
```

The exact batch sizes depend on thread timing and vary between runs. On a GPU, identical predictions are not guaranteed: a batched matrix multiply can add in a different order than a single-row one and change the last bits (chapter [14.1](../01-reproducibility/README.md)).

### Step 9: autoscaling a day of traffic

The HPA rule is one line plus its guards. The function `hpa_desired` implements it; check it on cases you can do by hand:

```python
from autoscale_sim import hpa_desired

cases = [
    ("90% busy, target 60%", dict(current=4, observed=0.90, target=0.6)),     # 4 * 1.5 = 6
    ("64% busy: inside the 10% band", dict(current=4, observed=0.64, target=0.6)),
    ("30% busy: halve", dict(current=4, observed=0.30, target=0.6)),
    ("far too busy, capped at max 10", dict(current=4, observed=3.0, target=0.6, max_replicas=10)),
    ("idle, held at min 2", dict(current=4, observed=0.01, target=0.6, min_replicas=2)),
]
for label, kw in cases:
    print(f"{label:34s} -> {hpa_desired(**kw)} replicas")
```

```text
90% busy, target 60%               -> 6 replicas
64% busy: inside the 10% band      -> 4 replicas
30% busy: halve                    -> 2 replicas
far too busy, capped at max 10     -> 10 replicas
idle, held at min 2                -> 2 replicas
```

Now a simulated day. `day_of_traffic` gives the requests per second seen in each of 1,440 minutes (Poisson arrivals): 150/s at night, a ramp up to 600/s in the morning, a 20-minute spike of +900/s at 14:00, and from 16:00 a bursty hour that is +500/s for 4 minutes of every 10. Each replica handles 200 requests/s, and the load is split evenly over the ready replicas, so each is an M/M/1 queue with mean time 1/(200 − load). A minute counts as bad when that mean exceeds 25 ms, which happens when utilisation passes 80%. New replicas take 2 minutes to become ready but are paid for from the minute they are requested. We compare fixed counts with the HPA rule (target 60% utilisation, 2 to 30 replicas), without and with a 10-minute scale-down stabilisation window:

```python
from autoscale_sim import day_of_traffic, simulate

rates = day_of_traffic(seed=0)
print(f"mean {rates.mean():.0f} req/s, peak minute {rates.max():.0f} req/s")
runs = [
    simulate(rates, name="fixed at 8 replicas", policy="fixed", fixed=8),
    simulate(rates, name="fixed at 13 replicas", policy="fixed", fixed=13),
    simulate(rates, name="HPA, no stabilisation", policy="hpa", stabilization=0),
    simulate(rates, name="HPA, 10-minute window", policy="hpa", stabilization=10),
]
print(f"{'policy':24s} {'replica-hours':>13s} {'minutes over target':>20s} {'scaling actions':>16s}")
for r in runs:
    print(f"{r.name:24s} {r.replica_hours:13.1f} {100 * r.bad_share:19.1f}% {r.actions:16d}")
```

```text
mean 385 req/s, peak minute 1506 req/s
policy                   replica-hours  minutes over target  scaling actions
fixed at 8 replicas              192.0                 1.4%                0
fixed at 13 replicas             312.0                 0.0%                0
HPA, no stabilisation             87.5                 2.7%               44
HPA, 10-minute window             97.1                 0.4%               11
```

Fixed-8 handles the plateau but is overwhelmed by the spike; fixed-13 is safe and costs three times what the autoscaler does. The HPA without a window follows the load for about a quarter of the cost of fixed-13, but pays for its lag: replicas requested at the start of a spike are not ready for 2 minutes, so the spike and each burst cost bad minutes. Look at what it does during the bursty hour (requested replicas per minute, 16:00 to 16:29):

```python
for r in runs[2:]:
    print(f"{r.name:24s}", r.trace[960:990])
```

```text
HPA, no stabilisation    [10, 10, 10, 10, 5, 5, 5, 5, 5, 5, 10, 10, 10, 10, 5, 5, 5, 5, 5, 5, 10, 10, 10, 10, 5, 5, 5, 5, 5, 5]
HPA, 10-minute window    [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]
```

Without a window the count swings between 5 and 10 and back with every burst, and each swing up starts a 2-minute wait for ready replicas. With a 10-minute window the scale-down is held at the recent maximum, so the second and later bursts find the capacity already there: fewer scaling actions, far fewer minutes over the target, and about 10% more replica-hours. A longer window buys more safety at more cost; the right length depends on how fast load returns and how long a replica takes to start. All numbers come from a toy model (M/M/1 queues, even load split, a made-up traffic day) and show the mechanisms, not what your service would do.

## Use it

NumPy's percentile is what you would use in practice; our version matches its default method.

```python
print(np.percentile(lat_ms, [50, 90, 99]).round(2).tolist())
```

Expected output:

```text
[12.0, 37.6, 228.76]
```

Production Python services are usually written with a web framework such as FastAPI, which turns most of the validation of Step 4 into a type declaration (row length and finite values are declared below; checks such as value ranges still need code) and runs under an asynchronous server. FastAPI is not installed in the book's setup, so this is optional:

```python
# no-run: requires `pip install fastapi uvicorn`; run with `uvicorn app:app --workers 4`
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI()


class PredictRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)           # reject NaN and infinity
    instances: list[Annotated[list[float], Field(min_length=30, max_length=30)]] = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    return {"predictions": predict_proba1(np.asarray(req.instances)).tolist(),
            "model_version": metadata["version"]}
```

Dedicated model servers (NVIDIA Triton Inference Server, TorchServe, TensorFlow Serving, and LLM servers such as vLLM, as of 2026) provide dynamic batching as configuration: in Triton, for example, a `dynamic_batching` block with preferred batch sizes and a maximum queue delay. LLM servers go further with **continuous batching**, admitting new sequences into a running batch at every generated token (chapter [12.18](../../12-llms/18-inference-optimization/README.md)). To scale replicas automatically in Kubernetes, you declare a HorizontalPodAutoscaler next to the deployment. The manifest is shown as text and is not run here (there is no cluster):

```yaml
# no-run: needs a Kubernetes cluster
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: model-server
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: model-server}
  minReplicas: 2
  maxReplicas: 30
  metrics:
    - type: Resource
      resource: {name: cpu, target: {type: Utilization, averageUtilization: 60}}
  behavior:
    scaleDown:
      stabilizationWindowSeconds: 600
```

Cloud platforms offer the same idea as managed scaling settings (minimum and maximum instances, a target utilisation or requests per instance). Whatever you deploy, package it in a container with pinned versions ([14.1](../01-reproducibility/README.md); [Gift and Deza 2021](#references) cover containers for serving), run several replicas behind a load balancer, and expose `/health` so the orchestrator can restart a replica that stops answering.

## Common mistakes

- **Reporting the mean latency.** It is pulled by outliers and hides the tail users feel. Report p50, p95 and p99, and set targets on p99.
- **Preprocessing in two places.** Training code scales features one way and the serving client another; predictions quietly degrade. Ship preprocessing inside the model artifact.
- **Trusting input.** Missing fields, wrong lengths, strings and NaN all produce a confident prediction from most models. Validate and return 400.
- **Running near 100% utilisation.** Waiting time grows like 1/(1 − ρ). A server that is "fine" at 70% load falls over at 95%. Leave headroom and autoscale on queue length or latency, not on CPU alone.
- **Autoscaling on CPU alone, with no stabilisation.** A model server can be saturated (long queue, high latency) at moderate CPU, and a rule without a scale-down window adds and removes replicas with every burst. Scale on a queue or latency signal where you can, set a window, and remember new replicas are not ready for a while.
- **Loading the model per request.** Unpickling a model inside the handler adds the load time to every call. Load once at start-up (or on a registry change), then serve from memory.

## Summary

- Prefer batch serving when inputs are known in advance; use online serving when they exist only at request time.
- Measure latency with percentiles; with fan-out, the per-call p99 becomes the typical page experience (1 − 0.99¹⁰⁰ ≈ 0.63).
- Little's law L = λW links load, latency and concurrency; waiting time explodes as utilisation λ/μ approaches 1.
- A call costs a + b·n for a batch of n, so batching raises capacity toward 1/b; dynamic batching closes a batch at `max_batch_size` or `max_wait`, trading a bounded wait for throughput.
- An autoscaler multiplies the replica count by observed/target, skips changes inside a tolerance band, stays within a minimum and maximum, scales down only to the recent maximum (stabilisation window), and still lags by the start-up time of a replica.
- A server validates input, carries preprocessing inside the artifact, reports the model version with each prediction, and exposes a health endpoint.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Olston, C., Fiedel, N., Gorovoy, K., et al. (2017). TensorFlow-Serving: Flexible, high-performance ML serving. *Workshop on ML Systems at NIPS 2017*. https://arxiv.org/abs/1712.06139
- Crankshaw, D., Wang, X., Zhou, G., Franklin, M. J., Gonzalez, J. E., Stoica, I. (2017). Clipper: A low-latency online prediction serving system. *NSDI 2017*. https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw
- Dean, J., Barroso, L. A. (2013). The tail at scale. *Communications of the ACM*, 56(2), 74–80. https://doi.org/10.1145/2408776.2408794
- Little, J. D. C. (1961). A proof for the queuing formula L = λW. *Operations Research*, 9(3), 383–387. https://doi.org/10.1287/opre.9.3.383
- Kleinrock, L. (1975). *Queueing Systems, Volume 1: Theory*. Wiley.
- Hyndman, R. J., Fan, Y. (1996). Sample quantiles in statistical packages. *The American Statistician*, 50(4), 361–365. https://doi.org/10.1080/00031305.1996.10473566
- Kubernetes documentation. Horizontal Pod Autoscaling: the algorithm, tolerance and stabilisation window. https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/
- Treveil, M., et al. (2020). *Introducing MLOps*, O'Reilly. Chapter 6, "Deploying to Production".
- Gift, N., Deza, A. (2021). *Practical MLOps*, O'Reilly. Chapter 3, "MLOps for Containers and Edge Devices"; Chapter 6 (observability and autoscaling) and Chapter 9 (Kubernetes replicas and the Horizontal Pod Autoscaler).
- Huyen, C. (2025). *AI Engineering*, O'Reilly. Chapter 9, "Inference Optimization" (batching and latency metrics).

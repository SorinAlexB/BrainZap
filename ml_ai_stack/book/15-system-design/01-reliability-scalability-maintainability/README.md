# 15.1 Reliable, scalable, maintainable systems

> Track: **Core** · Time: ~70 min · Prerequisites: [1.1 Complexity and Big-O](../../01-cs-foundations/01-complexity-and-big-o/README.md), [3.1 Probability basics](../../03-probability-and-statistics/01-probability-basics/README.md), [14.6 Model serving](../../14-ml-production/06-model-serving/README.md) (helpful, not required)
>
> You will be able to: tell faults from failures, compute the availability of a chain and of redundant copies, describe load with load parameters and performance with percentiles, predict how fan-out amplifies tail latency, merge latency data from many servers correctly, and reason about the fan-out-on-write versus fan-out-on-read trade-off.

This chapter accompanies chapter 1 of Martin Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Reliable, Scalable, and Maintainable Applications". Chapters 15.1 to 15.10 follow DDIA's chapters 1 to 11 in order; read the book chapter alongside this one if you have it. Everything here is paraphrased and the code is our own.

**Origin.** DDIA organised the study of data systems around them ([Kleppmann 2017](#references)). The observation that rare slow responses dominate large fan-out systems, and the term "tail at scale", come from Jeffrey Dean and Luiz André Barroso at Google ([Dean and Barroso 2013](#references)).

## Why this matters

You deploy a fraud model behind an API. Each scoring request reads features from 20 feature-store shards in parallel and then runs the model. Every shard answers in 10 ms almost always, and in about 200 ms one time in a hundred. The dashboard shows a mean shard latency of about 12 ms and everyone is happy, until the payments team reports that almost one checkout in five waits more than 100 ms. Nothing is broken. The request waits for the slowest of 20 calls, and 1 − 0.99²⁰ ≈ 0.18. Reasoning like this, about faults, load and percentiles, is what separates a model that works in a notebook from one that works for a million users.

## Intuition

A **data-intensive** application is one where the hard part is the data, its amount, its complexity, or how fast it changes, rather than CPU work. Almost every ML product is one: it stores raw events, computes features, trains, stores models, serves predictions and logs them. It is assembled from standard building blocks: databases, caches, search indexes, stream processors, batch jobs. When you glue them together behind an API, you have become a data-system designer, and three questions follow.

- **Reliable:** does it keep working correctly when things go wrong (disks die, code has bugs, people make mistakes)?
- **Scalable:** when load grows, do we have a reasonable way to keep performance acceptable?
- **Maintainable:** can many people, over years, operate it, understand it and change it?

```mermaid
flowchart LR
  U[Client] --> API[Prediction API]
  API --> C[(Cache)]
  API --> FS[(Feature store)]
  API --> M[Model server]
  API --> Q[[Event log / queue]]
  Q --> B[Batch training job]
  B --> R[(Model registry)]
  R --> M
  Q --> S[Stream job: fresh features]
  S --> FS
```

Each box is a data system someone else built. Your job is to know what each one promises and what happens between them.

## The idea, precisely

### Reliability: faults versus failures

A **fault** is one component deviating from its specification (a disk returns an error, a service times out). A **failure** is the system as a whole stopping providing its service to the user. You cannot make faults impossible, so you design **fault-tolerant** systems that keep faults from turning into failures. A reliable system is one that keeps working correctly, at the required performance, even when faults occur.

DDIA sorts faults into three kinds:

| Kind | Examples | Character | Main defence |
| --- | --- | --- | --- |
| Hardware | disk crash, RAM error, power loss, cloud VM vanishes | mostly random and independent | redundancy: RAID, spare machines, replicas (15.5) |
| Software | a bug triggered by one rare input on every node at once, a runaway process, a slow dependency, cascading failures | correlated, so they hit many nodes together | testing, isolation, crash-and-restart, monitoring, self-checks |
| Human | wrong config pushed, wrong command run | the leading cause of outages in at least one study of large internet services ([Oppenheimer et al. 2003](#references)) | good APIs, sandboxes, fast rollback, gradual rollout, telemetry |

Hardware faults at scale are not rare. If one disk has a mean time to failure (MTTF) of T years and failures are spread evenly, n disks see on average n / (365 T) failures a day. Disks are reported with MTTF of about 10 to 50 years, so a cluster of 10,000 disks loses roughly one disk per day (10,000 / (365 × 27) ≈ 1).

As clusters grow, more and more systems accept that whole machines will vanish and tolerate that in software (replicas, retries, automatic failover) rather than insisting on hardware that never fails. A side benefit is the **rolling upgrade**: patch and restart one node at a time while the others serve traffic, with no scheduled downtime ([15.4 Step 7](../04-encoding-and-evolution/README.md) shows what must be compatible while old and new versions run together).

Deliberately injecting faults (killing processes at random, as Netflix's Chaos Monkey does) makes sure the fault-tolerance code is exercised before a real fault arrives.

**How much reliability is enough?** It is tempting to think only a payment system needs it. A bug in a throwaway internal tool still costs people's time, a bug in a photo app can destroy the only copy of someone's memories, and a bad outage can bring legal and reputational costs. There are legitimate reasons to give up some reliability (a prototype for a market that may not exist, a product with very thin margins), but make that a conscious, written decision, not an accident.

**Availability arithmetic.** Availability A is the fraction of time a component works. If failures are independent:

```text
series (all must work):        A = A1 · A2 · ... · Ak
parallel (any one is enough):  A = 1 − (1 − A1)(1 − A2)...(1 − Ak)
downtime per year            = (1 − A) × 525,600 minutes
```

A request that passes through four services at 99.9% each sees 0.999⁴ ≈ 0.996 availability: chaining lowers availability. Three replicas at 99% each give 1 − 0.01³ = 0.999999, but only if they fail independently. A software bug that crashes all three at once is exactly the correlated fault that the formula ignores.

### Scalability: load and performance

"X is scalable" means nothing by itself. You must say what load grows, and which performance number must stay acceptable.

**Load parameters** are the few numbers that describe load for your system: requests per second, read/write ratio, number of concurrent users, cache hit rate, or, for a social network, the distribution of followers per user.

**Performance** for a batch job (training, a nightly feature backfill) is usually **throughput**: records or examples per second. For an online service it is **response time**: what the client waits from sending a request to receiving the answer. DDIA separates this from **latency**, the time a request spends waiting to be handled; response time also includes network delays and queueing.

Response time is a **distribution**, not a number. Run the same request twice and you get different times because of garbage-collection pauses, lost packets, page faults, queueing behind other requests. Report it with **percentiles**: sort the n measured times; the p-th percentile is the value below which p% of them fall. The median (p50) is the typical experience; **p95, p99 and p999** (the 99.9th) describe the **tail**. Amazon, for example, specifies internal services at the 99.9th percentile because the slowest requests often belong to the customers with the most data, who are often the most valuable ones. The mean is a poor summary: a few very slow requests move it a lot and it says nothing about how many users had a bad experience.

Percentiles appear in **service level objectives (SLOs)**, for example "p50 under 200 ms and p99 under 1 s, measured over 5 minutes, for 99.9% of the month". An SLA is an SLO written into a contract.

**Tail latency amplification.** Suppose a user request calls n backends in parallel and must wait for all of them. If each call is slow with probability p, independently, then

```text
P(user request is slow) = P(at least one call is slow) = 1 − (1 − p)ⁿ
```

because the request is fast only if all n calls are fast, which has probability (1 − p)ⁿ. With p = 0.01: n = 10 gives 0.096, n = 100 gives 0.634. A 1-in-100 event at the backend becomes the normal case at the front end ([Dean and Barroso 2013](#references)).

**Do not average percentiles.** The p99 of the union of two data sets is not the average of their p99s; there is no formula that gets it from the percentiles alone. Keep **histograms** (counts per latency bucket) per server and add the counts; any percentile of the sum is then right to within one bucket width.

### Approaches to coping with load

- **Scale up (vertical):** a bigger machine. Simple, eventually expensive and capped.
- **Scale out (horizontal), shared-nothing:** many machines, each with its own CPU, memory and disk, coordinating over the network. Stateless services (a model server holding a read-only model) scale out easily; stateful data systems need replication (15.5) and partitioning (15.6), which is why the rest of this part exists.
- **Elastic:** add machines automatically when load rises. Useful when load is unpredictable, at the cost of more moving parts.

There is no generic scalable architecture. A system for 100,000 small requests per second is shaped differently from one for 3 requests per minute that each read 2 GB. The architecture follows from the load parameters you expect to be common and the ones you expect to be rare.

**DDIA's worked example: home timelines.** Twitter (data from November 2012) handled about 4.6k new tweets per second on average (over 12k at peak), and about 300k home-timeline reads per second ([Krikorian 2012](#references), as summarised in DDIA). Two designs:

1. **Fan-out on read:** store each tweet once. To show a home timeline, look up everyone the user follows and merge their recent tweets. Cheap writes, expensive reads.
2. **Fan-out on write:** keep a cached timeline per user. When someone tweets, append the tweet to the cache of every follower. Cheap reads, expensive writes.

Reads outnumber writes by almost two orders of magnitude, so Twitter moved from design 1 to design 2. With about 75 followers per tweet on average, 4.6k tweets per second became about 345k cache writes per second. But averages hide the tail: an account with 30 million followers turns one tweet into 30 million writes. The final design is a hybrid: fan out on write for most accounts, and merge the few celebrity accounts in at read time. The **key load parameter is the distribution of followers per user**, not the request rate.

The same trade appears in ML as **batch versus online prediction**. Precomputing recommendations for every user each night is fan-out on write: reads become a lookup, but you pay for users who never come back and predictions go stale. Computing on request is fan-out on read: fresh, but every request pays the model's latency. Many production systems precompute for active users and fall back to online inference for the rest (15.14 returns to this).

### Maintainability

Most of the cost of software is in keeping it running and changing it, not in writing it. DDIA names three design principles:

- **Operability:** make routine tasks easy for the people running it: good monitoring, documented behaviour, sane defaults, no dependence on a single machine, predictable maintenance.
- **Simplicity:** remove *accidental* complexity, the complexity that comes from the implementation rather than the problem. The main tool is good **abstraction**: a clean interface that hides detail (SQL hides storage layout; a feature-store API hides where a feature was computed).
- **Evolvability:** make change easy. Requirements change; a system built from simple, well-abstracted parts is easier to change. Schema evolution (15.4) is one concrete form.

ML systems are famous for accidental complexity: glue code, pipeline jungles, configuration debt and hidden feedback loops ([Sculley et al. 2015](#references)).

## Build it

The code lives in [`src/ddia_reliability.py`](src/ddia_reliability.py). We import it rather than paste it, and show the important parts.

### Step 1: a latency distribution and its percentiles

We model one backend: a log-normal body with median 10 ms, plus a 1% chance of a 100-300 ms pause (a garbage-collection pause or a retransmitted packet). Our `percentile` interpolates linearly between the two nearest ranks, the same definition NumPy uses by default.

```python
import math

import numpy as np

from ddia_reliability import (LatencyHistogram, availability_parallel, availability_series,
                              downtime_per_year_minutes, expected_failures_per_day,
                              fanout_latencies, follower_counts, make_follow_graph, percentile,
                              prob_any_slow, sample_latencies, timeline_costs)

rng = np.random.default_rng(0)
t = sample_latencies(100_000, rng)
print(f"mean  {t.mean():6.1f} ms")
for p in [50, 95, 99, 99.9]:
    print(f"p{p:<4} {percentile(t, p):6.1f} ms")
```

Expected output:

```text
mean    12.9 ms
p50     10.0 ms
p95     20.1 ms
p99    118.8 ms
p99.9  290.0 ms
```

The mean (12.9 ms) is above the median because of the slow 1%, yet it gives no hint that one request in a hundred takes over 100 ms. p99 and p99.9 do.

### Step 2: tail latency amplification

Now a user request calls n backends in parallel and waits for the slowest. We count how often the user waits more than 100 ms and compare with 1 − (1 − p)ⁿ, p = 0.01.

```python
print(f"{'fan-out':>7} {'slow (sim)':>10} {'1-(1-p)^n':>10} {'p50 ms':>7} {'p99 ms':>7}")
for n in [1, 10, 100]:
    e = fanout_latencies(20_000, n, np.random.default_rng(n))
    print(f"{n:>7} {(e > 100).mean():>10.3f} {prob_any_slow(0.01, n):>10.3f} "
          f"{np.percentile(e, 50):>7.1f} {np.percentile(e, 99):>7.1f}")
```

Expected output:

```text
fan-out slow (sim)  1-(1-p)^n  p50 ms  p99 ms
      1      0.011      0.010    10.0   126.0
     10      0.093      0.096    18.8   291.5
    100      0.630      0.634   171.2   309.9
```

At fan-out 100 the *median* user request is slow: the backend's p99 has become the front end's p50. The simulation matches the formula to within sampling noise (20,000 requests give a standard error of about 0.003 on each fraction).

### Step 3: merging latency data from four servers

Three healthy servers and one sick one (5% slow requests). What is the p99 of all traffic?

```python
rng = np.random.default_rng(1)
servers = [sample_latencies(20_000, rng, slow_prob=sp) for sp in [0.001, 0.001, 0.001, 0.05]]
p99s = [percentile(s, 99) for s in servers]
print("per-server p99:", [round(x, 1) for x in p99s])
print(f"average of p99s:       {np.mean(p99s):6.1f} ms   (wrong)")
print(f"p99 of all raw values: {percentile(np.concatenate(servers), 99):6.1f} ms")

merged = None
for s in servers:
    h = LatencyHistogram(width_ms=1.0)
    h.record(s)
    merged = h if merged is None else merged.merge(h)
print(f"p99 of merged histogram: {merged.percentile(99):4.0f} ms   (within 1 ms bucket)")
```

Expected output:

```text
per-server p99: [25.7, 25.5, 25.7, 268.3]
average of p99s:         86.3 ms   (wrong)
p99 of all raw values:  161.6 ms
p99 of merged histogram:  162 ms   (within 1 ms bucket)
```

Averaging the percentiles is off by almost a factor of two. Adding histograms is exact up to the bucket width, and a histogram is small: real systems use log-spaced buckets such as HdrHistogram, or sketches such as the t-digest ([Dunning and Ertl 2019](#references)), so a few kilobytes cover microseconds to minutes.

### Step 4: availability and hardware faults

```python
print(f"4 services in series at 99.9%: {availability_series(*[0.999] * 4):.4f}")
print(f"3 replicas in parallel at 99%: {availability_parallel(0.99, 0.99, 0.99):.6f}")
for a in [0.99, 0.999, 0.9999]:
    print(f"{a:.2%} available -> {downtime_per_year_minutes(a):8.1f} min/year down")
print(f"10,000 disks, MTTF 27 years: {expected_failures_per_day(10_000, 27):.2f} failures/day")
```

Expected output:

```text
4 services in series at 99.9%: 0.9960
3 replicas in parallel at 99%: 0.999999
99.00% available ->   5256.0 min/year down
99.90% available ->    525.6 min/year down
99.99% available ->     52.6 min/year down
10,000 disks, MTTF 27 years: 1.01 failures/day
```

Each extra "nine" cuts allowed downtime tenfold: 99.9% allows under 9 hours a year, 99.99% under an hour.

### Step 5: fan-out on write versus fan-out on read

We build a synthetic social network of 10,000 users. Each draws 20 accounts with replacement, with probability proportional to 1/rank, so a few accounts gather most followers (duplicate draws and self-follows are removed, so a user follows about 17.8 distinct accounts on average). Then we compute the work of the hybrid design for several celebrity thresholds: accounts with more followers than the threshold are merged in at read time; all others are fanned out on write.

```python
graph = make_follow_graph(10_000, 20, np.random.default_rng(0))
followers = follower_counts(graph)
print(f"followers per user: mean {followers.mean():.1f}, median {np.median(followers):.0f}, "
      f"max {followers.max()}")
print(f"{'threshold':>10} {'writes/post':>12} {'max writes/post':>16} {'lookups/read':>13}")
for th in [math.inf, 1000, 100, -1]:
    c = timeline_costs(graph, th)
    print(f"{th:>10} {c['writes_per_post']:>12.1f} {c['max_writes_per_post']:>16.0f} "
          f"{c['lookups_per_read']:>13.2f}")
```

Expected output:

```text
followers per user: mean 17.8, median 4, max 8876
 threshold  writes/post  max writes/post  lookups/read
       inf         17.8             8876          1.00
      1000         12.6              979          6.12
       100          7.9              100         10.86
        -1          0.0                0         18.76
```

The mean follower count (17.8) is far above the median (4): a heavy tail. Pure fan-out on write (threshold ∞) makes reads a single lookup but lets one post cost 8,876 writes. Pure fan-out on read (threshold −1) costs nothing at write time but 18.8 lookups per read (the "1 +" in our lookup count is a cache read kept for comparability with the other rows; in this design the cached timeline is empty, so a real system would pay one lookup less). Notice that writes per post plus extra lookups per read (lookups minus the one cache read) is about 17.8 in every row: each follow edge costs either one write or one lookup, so the threshold only moves work between the two sides (exercise 4 proves it). With reads about 65 times more frequent than posts (300k / 4.6k in Twitter's numbers), pushing work to the write side wins on total work; the reason for the hybrid is the worst case. A threshold of 1,000 caps the most expensive post at 979 writes, so every post reaches its followers quickly, while reads cost about 6 lookups.

## Use it

NumPy implements percentiles with several definitions; the default (`method="linear"`) is ours. Others, such as `"nearest"` or `"inverted_cdf"` (nearest rank), give slightly different values on small samples and agree on large ones.

```python
small = [12.0, 15.0, 11.0, 300.0, 14.0, 13.0, 16.0, 12.0, 15.0, 13.0]
print(f"ours: {percentile(small, 90):.1f}  numpy linear: {np.percentile(small, 90):.1f}")
print(f"numpy inverted_cdf (nearest rank): {np.percentile(small, 90, method='inverted_cdf'):.1f}")
assert all(math.isclose(percentile(t, p), np.percentile(t, p)) for p in [1, 50, 99, 99.9])
print("matches numpy on 100,000 samples")
```

Expected output:

```text
ours: 44.4  numpy linear: 44.4
numpy inverted_cdf (nearest rank): 16.0
matches numpy on 100,000 samples
```

With ten values and one 300 ms outlier, the "p90" is 44.4 or 16.0 depending on the definition: on tiny samples, tail percentiles are fragile, so state the method and collect enough samples (to estimate p99.9 you need many thousands of requests per window).

In production you rarely compute percentiles yourself. Monitoring systems such as Prometheus record request durations into histogram buckets on each server and compute percentiles from the summed buckets (`histogram_quantile` in PromQL), which is Step 3 at scale ([Prometheus documentation](#references)).

## Common mistakes

- **Reporting the mean.** The mean hides the tail and moves with a handful of outliers. Report p50, p95, p99 (and p999 for high-fan-out services), over a stated window.
- **Averaging percentiles** across servers or time windows. Merge histograms instead.
- **Measuring on the server only.** Time spent queueing in front of the server (head-of-line blocking, where a few slow requests delay the fast ones behind them) is invisible to server-side timers. Measure at the client too.
- **Closed-loop load tests.** A load generator that waits for each response before sending the next one slows down exactly when the server does, keeps the queue short, and under-reports the tail. Send requests on a fixed schedule instead (exercise 5).
- **Assuming independence.** The series/parallel formulas and 1 − (1 − p)ⁿ assume independent faults. A bad config push or a shared dependency makes replicas fail together; redundancy does not help against correlated faults.

## Summary

- Reliable = keeps working correctly despite faults. A fault is one component misbehaving; a failure is the whole system stopping. Hardware faults are mostly independent, software and human faults are correlated and cause most outages.
- Availability multiplies in series, and 1 − Π(1 − Aᵢ) in parallel, assuming independence; each extra nine is ten times less downtime.
- Scalability needs load parameters (what grows) and a performance metric (throughput for batch, response-time percentiles for online).
- Fan-out to n backends turns a per-call slow probability p into 1 − (1 − p)ⁿ at the front end; at large fan-out the backend tail becomes the user's median.
- Never average percentiles; add histograms.
- Fan-out on write versus fan-out on read (and ML's batch versus online prediction) trades read cost against write cost; the right choice depends on the distribution of the load, not its average.
- Maintainability = operability, simplicity (fight accidental complexity with abstraction), evolvability.

Check yourself with [quiz.yaml](quiz.yaml) (answers included), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 1, "Reliable, Scalable, and Maintainable Applications".
- Dean, J., Barroso, L. A. (2013). The tail at scale. *Communications of the ACM*, 56(2), 74–80. https://doi.org/10.1145/2408776.2408794
- Oppenheimer, D., Ganapathi, A., Patterson, D. A. (2003). Why do Internet services fail, and what can be done about it? *USENIX Symposium on Internet Technologies and Systems (USITS)*.
- Krikorian, R. (2012). Timelines at scale. Talk at QCon San Francisco, November 2012.
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28*.
- Dunning, T., Ertl, O. (2019). Computing extremely accurate quantiles using t-digests. arXiv:1902.04023. https://arxiv.org/abs/1902.04023
- Prometheus documentation. Histograms and summaries. https://prometheus.io/docs/practices/histograms/

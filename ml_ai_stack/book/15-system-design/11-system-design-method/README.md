# 15.11 A method for system design

> Track: **Core** · Time: ~80 min · Prerequisites: [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md), [15.5 Replication](../05-replication/README.md), [15.6 Partitioning and sharding](../06-partitioning/README.md), [3.1 Probability basics](../../03-probability-and-statistics/01-probability-basics/README.md)
>
> You will be able to: turn a vague product request into requirements and numeric targets, estimate request rates, bandwidth, storage and server counts with unit-checked arithmetic, use Little's law and a queueing model to justify headroom, size a cache for a skewed workload, and write a design in the order requirements, estimates, API, data model, high-level design, bottlenecks.

This chapter pulls together the first half of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017): chapter 1's load parameters and percentiles, and the replication and partitioning of chapters 5 and 6, become a repeatable procedure. DDIA does not prescribe a procedure; the one here is a common engineering practice written down.

**Origin.** There is no single inventor of "back-of-the-envelope" design. The ingredients are older than software: the relation between arrival rate, time in the system and number in the system was proved by John Little ([Little 1961](#references)), the queueing notation used below comes from David Kendall ([Kendall 1953](#references)), and orders of magnitude for latencies of memory, disk and network were popularised for programmers by Jeff Dean's talks around 2009 ([Dean 2009](#references)).

## Why this matters

A team is asked for "a service that logs user clicks for the recommender". One engineer says it needs a distributed stream platform; another says one Postgres will do. Both are guessing. Ten minutes of arithmetic settles it: 50 million daily users each making 40 clicks is 2 billion events a day, about 23,000 events per second on average and about 69,000 at peak (21 MB/s of data) and over 200 TB stored for three months with replicas. That is not one Postgres. If it had come out at 2,000 events per second, it would be. The method of this chapter produces those numbers before anyone argues about technology, and then tells you which part of the design to worry about.

## Intuition

A design interview, a design document and a real design review all ask the same questions in the same order. Skipping one is the usual way to build the wrong thing.

| Step | Question | Output |
| --- | --- | --- |
| 1. Requirements | What must it do, for whom, how well, and what is out of scope? | Functional list; numeric targets (latency percentile, availability, durability, freshness) |
| 2. Estimates | How big is it? | Requests per second (average and peak), bandwidth, storage, number of machines |
| 3. API | What can clients ask for? | A handful of calls with inputs, outputs, errors, idempotency |
| 4. Data model | What is stored, keyed how, read how? | Entities, keys, access patterns, which store |
| 5. High-level design | Which components, and what does each request pass through? | A diagram with one path per request type |
| 6. Deep dive and bottlenecks | What breaks first, at 10 times the load or when a component fails? | A list of risks with a mitigation and a trade-off for each |

```mermaid
flowchart LR
  R[Requirements] --> E[Estimates]
  E --> A[API]
  A --> D[Data model]
  D --> H[High-level design]
  H --> B[Bottlenecks]
  B -. numbers change the design .-> E
```

The last arrow matters: the design is iterative. A bottleneck found in step 6 (one hot key carries a tenth of the traffic) sends you back to step 2 with a new number.

Two habits make the method work. **Write the number and its unit every time**: "23,000 per second", not "a lot". **State every assumption** where you use it, so that someone can challenge it, and so that it can later be replaced by a measurement. An estimate is a calculation from assumptions, not a fact.

## The idea, precisely

### Requirements: functional and non-functional

**Functional** requirements are behaviours: "accept click events; deliver them to the training pipeline". **Non-functional** requirements are qualities, and they are where designs differ: latency (as a percentile, [15.1](../01-reliability-scalability-maintainability/README.md)), availability, durability (can we ever lose an event?), consistency (can a reader see stale data, and for how long?), freshness (how soon must an event reach the feature job?), cost. Convert each into a number or a yes/no. "Fast" is not a requirement; "p99 under 100 ms" is. Also write down what is **out of scope**; unbounded scope is the commonest reason a design never finishes.

### Estimation rules

1. **Convert everything to per-second first.** A daily count divided by 86,400 is the average rate. Since 86,400 is close to 10⁵, one million per day is about 12 per second (1,000,000 / 86,400 = 11.6).
2. **Peak is a multiple of average**, because traffic follows the day. Use a factor from data if you have it; 2 to 5 is a common assumption for consumer products. State which you used, and design for the peak.
3. **Bandwidth** = rate × bytes per message. **Storage** = records per day × bytes per record × days retained × replicas × overhead (indexes, free space).
4. **Round to two significant figures.** 23,148 events per second claims more than the inputs justify; 23,000 does not.
5. **Keep units** and check them: a quantity in bytes cannot be added to one in seconds, and bits per second must be divided by 8 to compare with bytes per second.
6. **Sanity-check against a known scale**: does a single machine do this? A laptop SSD sequentially writes hundreds of megabytes per second; a well-tuned single database server handles on the order of thousands to tens of thousands of simple transactions per second. If your number is far below, a single node may suffice and the design is much simpler.

For orders of magnitude of latency, these figures, in the spirit of Dean's list, are approximate and date from around 2010; hardware has moved (SSDs and networks are faster now), but the ratios still guide intuition: a main-memory reference takes about 100 ns; a round trip within one datacenter about 0.5 ms; a disk seek about 10 ms; a round trip between continents about 150 ms. Memory is about a hundred thousand times faster than a disk seek, and a network call to another machine in the same room costs thousands of memory references. Measure, do not trust a table, for anything that matters.

### Little's law: requests in flight

If requests arrive at an average rate λ and each spends an average time W in the system, the average number in the system is

```text
L = λ · W
```

This holds for any stable system whatever the arrival pattern or service order ([Little 1961](#references)). At 70,000 requests per second with a 20 ms average, 70,000 × 0.020 = 1,400 requests are in flight: that is how many connections, threads or queue slots the service holds at once. A database with a 100-connection limit cannot be called directly by such a service.

### Why you cannot run servers at 100%: the single-server queue

Suppose requests arrive at random at rate λ per second (a Poisson process) to one server that takes an exponentially distributed time with mean 1/μ to serve each, one at a time, first come first served. This is the **M/M/1 queue** in Kendall's notation. Its utilisation is ρ = λ/μ, and for λ < μ the time a request spends in the system (waiting plus service) is exponentially distributed with rate μ − λ. So

```text
mean response time   W = 1 / (μ − λ)
p-quantile             = −ln(1 − p) / (μ − λ)       (p99: ln 100 = 4.6 times the mean)
```

Take μ = 100 requests per second (10 ms service). At λ = 50 the mean response is 20 ms; at λ = 90 it is 100 ms; at λ = 99 it is a full second. Response time does not rise in proportion to load; it blows up as ρ approaches 1. That is the reason to provision for 50 to 70% utilisation at peak, not 100%, and why a service that "handles 100 requests per second in the load test" should be planned for far fewer. The exact formula is for one idealised queue, and real systems differ (many servers, non-exponential service, bursts), but the shape is right and it is the first model to try. The simulation below checks it.

### Caches on a skewed workload

Reads concentrate on popular items. If the item of popularity rank r is requested with probability proportional to 1/r (Zipf, as in [15.6](../06-partitioning/README.md)), a cache holding the c most popular of n items has hit rate H_c / H_n, where H_k = 1 + 1/2 + … + 1/k is the harmonic number and H_k ≈ ln k + 0.577. For n = 10⁷ and c = 10⁵ (1% of the items): (ln 10⁵ + 0.577) / (ln 10⁷ + 0.577) = 12.09 / 16.70 = 0.724. A cache with 1% of the data absorbs 72% of the reads, but ten times more cache (10% of the items) adds only about 14 points, so cache sizing has strongly diminishing returns. With a hit rate h, hit latency a and miss latency b, the average latency is h·a + (1 − h)·b; the tail is set by the misses ([Dean and Barroso 2013](#references)).

## Build it

The code lives in [`src/sysmethod_calc.py`](src/sysmethod_calc.py).

### Step 1: arithmetic that checks its units

`Q` stores a number with units. Multiplying and dividing combine units, adding mismatched units raises an error, and `.to(unit)` converts or refuses.

```python
import numpy as np

from sysmethod_calc import (Q, Workload, downtime_budget, effective_latency, littles_law,
                            mm1_mean_response, mm1_response_percentile, round_sig, servers_needed,
                            simulate_mm1, zipf_cache_hit_rate)

print(round(Q(1_000_000, "req/day").to("req/s"), 2), "req/s from one million requests per day")
print(Q(10, "Gbit/s").to("GB/s"), "GB/s in a 10 gigabit link")
print(Q(5, "TB").to("GB"), "GB in 5 TB (decimal units)")
try:
    Q(5, "GB") + Q(3, "s")
except ValueError as err:
    print("error:", err)
try:
    Q(100, "MB/s").to("req/s")
except ValueError as err:
    print("error:", err)
```

```text
11.57 req/s from one million requests per day
1.25 GB/s in a 10 gigabit link
5000.0 GB in 5 TB (decimal units)
error: unit mismatch: B vs s
error: cannot convert B/s to req/s
```

A 10 Gbit/s link carries 1.25 GB/s, the factor of 8 that often gets forgotten. The two errors are the point: adding bytes to seconds, or reading a byte rate as a request rate, are slips that a dimension check turns into exceptions instead of wrong designs.

### Step 2: the estimate for a click-logging pipeline

Our running example: log click events for a recommender. Assumptions, all stated: 50 million daily active users, 40 events per user per day, 300 bytes per event (JSON with ids, type, timestamp and context), peak 3 times the average, 90 days retained hot, 3 replicas, 1.3 times overhead.

```python
w = Workload(daily_active_users=50e6, events_per_user_per_day=40, bytes_per_event=300,
             peak_factor=3.0, retention_days=90, replication=3, storage_overhead=1.3)
for name, value in w.report().items():
    print(f"{name:>20}: {value:,}")
```

```text
      events_per_day: 2,000,000,000.0
    avg_events_per_s: 23,000.0
   peak_events_per_s: 69,000.0
       peak_MB_per_s: 21.0
      raw_TB_per_day: 0.6
           stored_TB: 210.0
```

Check by hand: 50 × 10⁶ × 40 = 2 × 10⁹ events a day; ÷ 86,400 = 23,148 per second; × 3 = 69,444 at peak; × 300 B = 20.8 MB/s; 2 × 10⁹ × 300 B = 600 GB a day; × 90 days = 54 TB; × 3 replicas × 1.3 = 210.6 TB. The report rounds to two significant figures. The conclusion is immediate: tens of thousands of writes per second and hundreds of terabytes do not fit one machine, so the data must be partitioned ([15.6](../06-partitioning/README.md)) and replicated ([15.5](../05-replication/README.md)).

### Step 3: requests in flight and server count

Clients send events in batches of 10, so the peak request rate is a tenth of the event rate. Assume an ingest server does 3,000 requests per second at saturation in a load test (an assumption to replace with a measurement), and plan for 60% utilisation at peak plus one spare for failures.

```python
peak_requests = w.peak() / Q(10, "event/req")      # events per second divided by events per request: the unit check applies
print("peak requests/s:", round(peak_requests.to("req/s"), 1))
in_flight = littles_law(peak_requests, Q(20, "ms"))
print("requests in flight at 20 ms:", round(in_flight.to("req")))
n = servers_needed(peak_requests, Q(3000, "req/s"), max_utilization=0.6, spare=1)
print("ingest servers:", n)
print("downtime allowed per 30 days at 99.9%:", round(downtime_budget(0.999, Q(30, "day")).to("min"), 1), "minutes")
```

```text
peak requests/s: 6944.4
requests in flight at 20 ms: 139
ingest servers: 5
downtime allowed per 30 days at 99.9%: 43.2 minutes
```

6,944 requests per second at a 20 ms average keeps 139 requests in flight. At 60% of 3,000 = 1,800 per server, 6,944 / 1,800 = 3.86, so 4 servers plus 1 spare is 5. The 99.9% target allows 43.2 minutes of downtime in 30 days; a design with a single ingest server cannot promise it through deployments and crashes.

### Step 4: the queue that justifies headroom

Simulate one server with μ = 100 requests per second, 200,000 customers at each utilisation, and compare with the formulas.

```python
mu = 100.0
print(" rho   mean ms (formula / sim)   p99 ms (formula / sim)")
for rho in [0.5, 0.7, 0.9, 0.95]:
    lam = rho * mu
    r = simulate_mm1(lam, mu, 200_000, seed=1)
    print(f"{rho:>4}   {1000 * mm1_mean_response(lam, mu):7.1f} / {1000 * r.mean():7.1f}"
          f"      {1000 * mm1_response_percentile(lam, mu, 0.99):7.1f} / {1000 * np.percentile(r, 99):7.1f}")
```

```text
 rho   mean ms (formula / sim)   p99 ms (formula / sim)
 0.5      20.0 /    20.0         92.1 /    91.8
 0.7      33.3 /    33.4        153.5 /   157.3
 0.9     100.0 /   104.0        460.5 /   502.1
0.95     200.0 /   217.9        921.0 /   962.0
```

The simulation agrees with the formulas within about 10% (at 0.9 the p99 is 502 ms against 460 ms; the highest utilisations vary most between seeds, because queues at ρ near 1 take very long to settle). Going from 50% to 90% utilisation multiplies the mean response by five and the p99 by five, from 92 ms to 460 ms, though the machine did "only" 1.8 times the work. Capacity planning at 90% means every burst becomes a latency incident.

### Step 5: how big a cache?

Check the Zipf hit-rate formula against a simulation, on a smaller catalogue so that it runs fast, then apply it to the large one.

```python
n_items, c = 100_000, 1_000
p = 1.0 / np.arange(1, n_items + 1)
p /= p.sum()
draws = np.random.default_rng(0).choice(n_items, size=200_000, p=p)
print("formula :", round(zipf_cache_hit_rate(n_items, c), 4))
print("simulated:", round(float(np.mean(draws < c)), 4))
h = zipf_cache_hit_rate(10**7, 10**5)
print("10M items, cache the top 1%: hit rate", round(h, 3),
      "-> average latency", round(effective_latency(h, 1.0, 20.0), 1), "ms (1 ms hit, 20 ms miss)")
for frac in [0.001, 0.01, 0.1]:
    print(f"cache {frac:>5.1%} of items: hit rate {zipf_cache_hit_rate(10**7, int(10**7 * frac)):.3f}")
```

```text
formula : 0.6191
simulated: 0.6204
10M items, cache the top 1%: hit rate 0.724 -> average latency 6.2 ms (1 ms hit, 20 ms miss)
cache  0.1% of items: hit rate 0.586
cache  1.0% of items: hit rate 0.724
cache 10.0% of items: hit rate 0.862
```

The hit rate is 72% at 1%, and 10 times more cache memory buys only about 14 more points. Whether that is worth it depends on the cost of a miss, which is another number to estimate.

### Step 6: the full design, in the order of the method

The pipeline we sized, written as a short design document.

**1. Requirements.** Functional: accept click events from mobile and web clients; deliver each event to (a) a streaming job that updates features within a few seconds and (b) the nightly training job. Non-functional: ingest p99 under 100 ms; 99.9% availability; no event acknowledged and then lost (durability); duplicates tolerated at the source but removed downstream; events retained 90 days hot. Out of scope: dashboards, exactly-once delivery to third parties.

**2. Estimates** (Steps 2 and 3): 23,000 events per second on average and 69,000 at peak; 21 MB per second; about 210 TB at 3 replicas; about 5 ingest servers at batches of 10.

**3. API.**

```text
POST /v1/events        body: {"events": [ {event_id, user_id, item_id, type, ts, context}, ... up to 500 ]}
                       200 {"accepted": n}    429 retry later with Retry-After    400 invalid (names the bad event)
```

`event_id` is a client-generated unique id, which makes retries **idempotent**: if the response is lost and the client resends, the pipeline can drop the duplicate by id.

**4. Data model.** An append-only event log, partitioned by a hash of `user_id` so that one user's events stay in order and the 69,000 writes per second spread over many partitions ([15.6](../06-partitioning/README.md)); each partition replicated 3 times ([15.5](../05-replication/README.md)). Reads are by scanning a time range (training) or by following the log (streaming), never by random lookup, which is why a log and not a database table.

**5. High-level design.**

```mermaid
flowchart LR
  C[Clients] --> LB[Load balancer]
  LB --> I[Ingest servers x5, stateless]
  I --> L[(Partitioned replicated log)]
  L --> S[Streaming job: fresh features]
  L --> W[Writer: hourly files to object storage]
  S --> F[(Feature store)]
  W --> T[Nightly training job]
```

**6. Bottlenecks and trade-offs.**

- *Bursts.* Peak is an assumption. The log is a buffer: if the ingest tier receives 3 times the planned load for a minute, events queue in the log and consumers catch up. Clients get 429 only if the buffer itself fills. Trade-off: freshness degrades while consumers lag.
- *Hot partition.* One bot user sending 10,000 events per second would overload its partition. Mitigation: per-user rate limit at the ingest tier ([15.13](../13-system-design-case-studies/README.md)); trade-off: some real data from heavy users is rejected.
- *Duplicates.* At-least-once delivery means duplicates; downstream jobs deduplicate by `event_id` within a window. Trade-off: state in the stream job.
- *Schema change.* Events gain fields over years. Use a versioned, backward-compatible encoding (15.4).
- *Training/serving skew.* The streaming job and the nightly job must compute the same features from the same events ([15.14](../14-ml-system-design/README.md)).
- *Cost.* 210 TB for 90 days is the dominant cost; compression, a shorter hot retention or sampling low-value events are the levers, and each changes the estimate in step 2.

## Use it

The only independent check we need is that the closed-form queue results agree with an independent computation, and that our unit conversions agree with plain arithmetic. SciPy's exponential distribution gives the M/M/1 response-time quantile independently:

```python
from scipy import stats

lam, mu = 90.0, 100.0
print("p99 formula :", round(mm1_response_percentile(lam, mu, 0.99), 6))
print("scipy expon :", round(float(stats.expon(scale=1 / (mu - lam)).ppf(0.99)), 6))
print("plain arithmetic, TB stored:", round(2e9 * 300 * 90 * 3 * 1.3 / 1e12, 1),
      "| Q:", round(w.storage().to("TB"), 1))
print("two significant figures of 23148.1:", round_sig(23148.1, 2))
```

```text
p99 formula : 0.460517
scipy expon : 0.460517
plain arithmetic, TB stored: 210.6 | Q: 210.6
two significant figures of 23148.1: 23000.0
```

For real work, a spreadsheet or a few lines of Python with explicit unit names serves the same purpose. The libraries `pint` and `astropy.units` are full unit systems if you need them; they are not installed here, and `Q` shows the idea in under a hundred lines.

## Common mistakes

- **Designing before estimating.** Choosing technologies first, then computing numbers that happen to fit. Compute, then choose.
- **Designing for the average.** Systems fail at the peak and at the tail. Use a peak factor and percentiles.
- **Units slips.** Per day versus per second (a factor of 86,400), bits versus bytes (8), decimal versus binary prefixes (a 2.4% difference per prefix step, about 10% at tera), and forgetting replication in the storage estimate (3 times).
- **Planning for 100% utilisation.** Response time diverges as utilisation approaches 1 (Step 4). Plan for 50 to 70% at peak.
- **False precision.** "23,148.1 requests per second" from assumptions known to one digit. Round to two significant figures.
- **Skipping non-functional numbers.** Without a latency percentile, an availability target and a freshness bound you cannot tell whether a design is acceptable, and "it should be scalable" settles nothing.
- **Never going back.** A bottleneck that is not fed back into the estimates is a note, not a design.

## Summary

- Work in this order: requirements (with numbers), estimates, API, data model, high-level design, bottlenecks; feed what you learn back into the estimates.
- Convert to per-second, take a peak factor, multiply by size and retention and replicas, keep units, round to two significant figures, state assumptions.
- Little's law, L = λ·W, gives requests in flight: 70,000 per second at 20 ms is 1,400.
- In an M/M/1 queue the mean response is 1/(μ − λ) and the p99 is 4.6 times that; it diverges as utilisation nears 1, so provision for 50 to 70% at peak plus spares.
- Under a Zipf workload a small cache absorbs most reads (1% of items, 72% of reads for 10⁷ items) with sharply diminishing returns.
- A write-up that names its assumptions, risks and trade-offs is more valuable than a diagram with brand names.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapters 1, 5 and 6.
- Little, J. D. C. (1961). A proof for the queuing formula L = λW. *Operations Research*, 9(3), 383-387. https://doi.org/10.1287/opre.9.3.383
- Kendall, D. G. (1953). Stochastic processes occurring in the theory of queues and their analysis by the method of the imbedded Markov chain. *Annals of Mathematical Statistics*, 24(3), 338-354. https://doi.org/10.1214/aoms/1177728975
- Dean, J. (2009). Designs, lessons and advice from building large distributed systems. Keynote, ACM SIGOPS LADIS 2009. (Source of the widely circulated latency orders of magnitude; figures are approximate and dated.)
- Dean, J., Barroso, L. A. (2013). The tail at scale. *Communications of the ACM*, 56(2), 74-80. https://doi.org/10.1145/2408776.2408794

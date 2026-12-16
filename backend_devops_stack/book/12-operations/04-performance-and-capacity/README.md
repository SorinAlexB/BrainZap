# 12.4 Performance, load testing and capacity

> Track: **Core** · Time: ~20 min · Prerequisites: [12.1 Observability](../01-observability/README.md), [1.6 Concurrency, parallelism and async I/O](../../01-foundations/06-concurrency-and-async-io/README.md)
>
> You will be able to: design a load test that measures what matters, avoid coordinated omission, find bottlenecks with profiling and the USE method, and plan capacity from measured throughput, headroom and growth.

## Why this matters

"Can we handle Black Friday?" is a question you want to answer with data weeks before, not on the day. Load tests also catch the things functional tests miss: a connection pool that saturates at 300 requests per second, a lock that serialises all writes, a memory leak that only appears after an hour, a dependency that falls over first. And most performance work is wasted unless it targets the actual bottleneck, which is rarely where people guess.

## The essentials

### Know what you are measuring

- **Throughput**: requests per second the system completes successfully.
- **Latency** at percentiles (p50, p95, p99) at a given throughput. Latency without the load level is meaningless.
- **Saturation point**: the throughput at which latency starts rising sharply. Queueing theory explains the shape: as utilisation approaches 100%, waiting time grows without bound (for a simple single-server queue it scales like 1 / (1 − utilisation)), so plan to run well below it.

### Kinds of load tests

| Test | Question | Shape |
| --- | --- | --- |
| Load | Do we meet SLOs at expected peak? | Ramp to target, hold |
| Stress | Where and how do we break? | Ramp beyond capacity until failure |
| Soak | Do we degrade over time (leaks, growing queues)? | Normal load for hours |
| Spike | Do we survive sudden bursts (and autoscale in time)? | Jump from low to high |

### Realistic tests

- Use a realistic **mix** of endpoints and data (not the same cached product ID a million times).
- Test in an environment sized like production, or in production itself with care (off-peak, with synthetic accounts, behind flags).
- Use an **open model** (requests arrive at a fixed rate regardless of how fast responses come back) for user-facing traffic. Closed-model tools, where each virtual user waits for a response before sending the next request, slow down when the system slows down and hide latency: this is **coordinated omission**, described by Gil Tene. Tools like k6 (arrival-rate executors), Gatling (open injection profiles) and wrk2 support open models.
- Watch the system under test, not only the load tool: RED and USE dashboards (chapter 12.1), database metrics, pool saturation, GC pauses.
- Make sure the load generator itself is not the bottleneck.

### Finding the bottleneck

```mermaid
flowchart TD
  Slow[Slow or failing under load]:::risk --> USE{"Any resource saturated?<br/>CPU, memory, pools, locks, I/O"}
  USE -->|"yes"| Fix1[Raise the limit or reduce use of it]:::service
  USE -->|"no"| TR{"Traces: which span<br/>dominates slow requests?"}
  TR -->|"database span"| DB["EXPLAIN: indexes,<br/>N+1, locks"]:::data
  TR -->|"downstream call"| DS["Timeouts, caching,<br/>async, parallel calls"]:::service
  TR -->|"own code"| PR["Profile: flame graph,<br/>allocations, GC"]:::service
  Fix1 -->|"measure again"| Slow
  DB -->|"measure again"| Slow
  DS -->|"measure again"| Slow
  PR -->|"measure again"| Slow
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Check saturation first, then let traces point at the slow span, fix the biggest contributor and measure again.*

1. Look at **saturation** first (USE): which resource is at its limit? CPU, memory, disk I/O, network, connection pool, thread pool, database locks, a downstream rate limit.
2. Use **traces** to find which span dominates slow requests.
3. **Profile** the hot service: CPU profiles and flame graphs show where time goes; allocation profiles show memory churn. Continuous profiling in production (Pyroscope, Parca, or vendor tools) makes this always available.
4. Fix the biggest contributor, measure again. Amdahl's law: speeding up a part that takes 10% of the time can never improve the total by more than 10%.

Common backend bottlenecks, in rough order of frequency: missing indexes and N+1 queries; undersized connection pools (or too many connections for the database); synchronous calls to slow dependencies; lock contention (hot rows, global locks); serialisation of large payloads; garbage collection; logging too much.

### Capacity planning

1. Measure **per-instance capacity**: the throughput one instance sustains within SLO.
2. Forecast **peak demand**: historic peaks, growth trend, known events (campaigns, seasons).
3. Add **headroom**: for losing one availability zone (with three zones, the remaining two must carry the peak), for deploys (rolling updates remove instances), and for forecast error.
4. Check the **shared** dependencies: the database, caches and third-party rate limits do not scale with your instance count.

Worked example: peak forecast 3,000 requests per second; one instance handles 250 within SLO; with 30% headroom you need 3,000 × 1.3 / 250 ≈ 16 instances; to survive one of three zones failing, the other two must hold 16, so run 24 (8 per zone). Then verify that the database can handle the corresponding query load.

### Autoscaling is not capacity planning

Autoscaling handles gradual change, but it reacts in minutes (new instances, new nodes, warm-up), it is bounded by maximums and quotas, and it does not scale your database. Load-test the spike and make sure minimums cover the first minutes.

## In practice

A k6 load test with an open model and SLO thresholds:

```javascript
import http from 'k6/http';
import { check } from 'k6';

export const options = {
  scenarios: {
    peak: {
      executor: 'ramping-arrival-rate',   // open model: fixed arrival rate
      startRate: 50, timeUnit: '1s',
      preAllocatedVUs: 200, maxVUs: 2000,
      stages: [
        { target: 500, duration: '5m' },  // ramp to expected peak
        { target: 500, duration: '15m' }, // hold
      ],
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.001'],      // matches a 99.9% availability SLO
    http_req_duration: ['p(99)<300'],     // matches a 300 ms latency objective
  },
};

export default function () {
  const id = Math.floor(Math.random() * 100000) + 1;
  const res = http.get(`https://staging.example.com/orders/${id}`);
  check(res, { 'status is 200 or 404': (r) => r.status === 200 || r.status === 404 });
}
```

## Production checklist

- [ ] Per-instance capacity is measured and documented, and re-measured after major changes.
- [ ] Load tests with an open model and SLO thresholds run before big launches and on a schedule.
- [ ] Soak tests have shown no leaks over hours.
- [ ] Capacity covers forecast peak plus headroom for a zone loss and deploys.
- [ ] Shared dependencies (database, caches, third parties) are included in the plan.
- [ ] Autoscaling minimums cover sudden spikes until scale-out completes.
- [ ] Profiling is available in production (continuous or on demand).

## Common mistakes

- **Closed-model load tests.** Coordinated omission makes latency look far better than users experience.
- **Testing one cached endpoint.** Unrealistically high numbers.
- **Optimising without measuring.** Weeks spent on code that accounts for 2% of the time.
- **Planning for average load.** Peaks and zone failures are what break you.
- **Forgetting the database.** Fifty more app instances mean fifty more connection pools.

## Summary

- Measure throughput and percentile latency together; latency climbs steeply as utilisation nears 100%.
- Run load, stress, soak and spike tests with realistic data and an open model.
- Find the bottleneck with saturation metrics, traces and profiles; fix the biggest contributor first.
- Capacity = forecast peak × headroom / per-instance capacity, sized to survive a zone loss.
- Autoscaling helps but reacts slowly and does not scale shared dependencies.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Brendan Gregg, *Systems Performance*, 2nd ed. (Addison-Wesley, 2020), and his pages on [flame graphs](https://www.brendangregg.com/flamegraphs.html) and the [USE method](https://www.brendangregg.com/usemethod.html).
- *The Site Reliability Workbook*, chapter 11, [Managing Load](https://sre.google/workbook/managing-load/): load balancing, autoscaling and load shedding working together at Google.
- Mor Harchol-Balter, *Performance Modeling and Design of Computer Systems: Queueing Theory in Action* (Cambridge University Press, 2013), if you want the queueing theory properly.

### Watch

- Gil Tene, [How NOT to Measure Latency](https://qconsf.com/sf2015/presentation/how-not-measure-latency.html) (QCon San Francisco, 2015). The talk on coordinated omission and percentiles; also on YouTube and InfoQ.

### Reference

- [Grafana k6 documentation](https://grafana.com/docs/k6/latest/), especially open and closed models and arrival-rate executors.
- [Gatling documentation](https://docs.gatling.io/) and [Locust documentation](https://docs.locust.io/).
- [Pyroscope](https://grafana.com/docs/pyroscope/latest/) for continuous profiling.

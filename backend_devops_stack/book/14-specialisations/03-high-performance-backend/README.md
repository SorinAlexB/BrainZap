# 14.3 High-performance backend: profiling and efficient I/O

> Track: **Deep** · Time: ~20 min · Prerequisites: [12.4 Performance, load testing and capacity](../../12-operations/04-performance-and-capacity/README.md), [1.6 Concurrency and async I/O](../../01-foundations/06-concurrency-and-async-io/README.md)
>
> You will be able to: find where time and memory really go with profilers and flame graphs, analyse a system with the USE method, reduce allocations and copies, and choose efficient I/O, batching and connection strategies.

## Why this matters

Some backends are bound by money (thousands of cores), some by latency (trading, ad bidding, games, real-time APIs), and some by a single hot path that dominates everything. Performance engineers turn "it is slow" into a measured cause and a targeted fix. The daily loop is: define the goal (p99 under 50 ms at 20,000 requests per second), measure, profile, change one thing, measure again. Guessing is the enemy; most intuition about where time goes is wrong.

## The essentials

### Method before tools

- **Set a target** with a percentile and a load, from the SLO ([12.2](../../12-operations/02-slos-and-alerting/README.md)).
- **USE method** (Brendan Gregg) for every resource: Utilisation, Saturation, Errors, across CPU, memory, disk, network and locks or pools.
- **RED** for services: Rate, Errors, Duration.
- **Amdahl's law**: speeding up a part that takes 5 percent of the time can never gain more than 5 percent.

### Profiling

```mermaid
flowchart TB
  Slow[Symptom: p99 latency too high]:::risk -->|"check resources with USE"| Res{Which resource<br/>is saturated?}:::note
  Res -->|"CPU busy"| CPU[CPU profile:<br/>on-CPU flame graph]:::service
  Res -->|"CPU idle but slow"| Off[Off-CPU profile, traces:<br/>waiting on I/O, locks, pools]:::service
  Res -->|"memory growing, GC busy"| Mem[Heap and allocation profile]:::service
  CPU -->|"hot function found"| Fix[Optimise the hot path]:::infra
  Off -->|"pool exhausted or slow query"| Fix
  Mem -->|"allocation hotspot"| Fix
  Fix -->|"benchmark and load test again"| Verify[Compare against baseline]:::data
  Verify -.->|"no improvement"| Res
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Choose the profile from the saturated resource: on-CPU for busy CPUs, off-CPU and traces when threads wait, heap profiles when memory and garbage collection dominate.*

- **Flame graphs** show stack samples: width is time, so look for wide plateaus.
- **Language profilers**: Go `pprof`, Java Flight Recorder and async-profiler, Python `py-spy`, Node.js `--cpu-prof` and clinic.js, Rust and C with `perf`.
- **Continuous profiling** in production (Grafana Pyroscope, Parca, cloud profilers, often eBPF-based) shows real workloads with low overhead.
- **Microbenchmarks** (Go `testing.B`, JMH, pytest-benchmark) confirm a change, but always re-check with a realistic load test.

### Where backend time usually goes

| Hotspot | Fix |
| --- | --- |
| Database round trips, N+1 queries | Batch, join, cache, add the right index ([4.2](../../04-data/02-postgres-in-production/README.md)) |
| Serialisation (JSON) | Faster codecs, fewer fields, binary protocols for internal calls |
| Allocations and garbage collection | Reuse buffers, pre-size collections, avoid boxing, pool objects carefully |
| Lock contention | Shard locks, lock-free structures, reduce critical sections |
| Connection setup | Keep-alive, connection pools sized to the downstream, HTTP/2 multiplexing |
| Blocking I/O on event loops | Move to async I/O or worker pools ([1.6](../../01-foundations/06-concurrency-and-async-io/README.md)) |
| Logging in hot paths | Sample, use structured async logging |

### Efficient I/O

- **Batch and pipeline**: one query for 100 ids, Redis pipelining, Kafka producer batching with `linger.ms`.
- **Back-pressure**: bounded queues and pools so overload sheds load instead of growing memory ([7.8](../../07-architecture/08-resilience-patterns/README.md)).
- **Zero-copy and kernel interfaces**: `sendfile`, `io_uring` on Linux for very high I/O rates, and tuning socket buffers only after measurement.
- **Tail latency**: hedged requests, timeouts, and avoiding head-of-line blocking matter more than averages.

## In practice

Profiling a Go service in production-like load:

```bash
# Service exposes net/http/pprof on an internal port
go tool pprof -http=:8081 http://orders-api:6060/debug/pprof/profile?seconds=30   # CPU
go tool pprof -http=:8082 http://orders-api:6060/debug/pprof/heap                 # memory
# Compare before and after a change
go test -bench=BenchmarkEncodeOrder -benchmem -count=10 ./... > new.txt
benchstat old.txt new.txt
```

Look at the flame graph's widest frames first, fix one thing, and use `benchstat` to confirm the gain is statistically real before load testing again.

## Production checklist

- [ ] Performance goals are stated as percentiles at a given load.
- [ ] Continuous profiling or on-demand profiling is available in production safely.
- [ ] Benchmarks for hot paths run in CI and regressions are flagged.
- [ ] Pools, queues and timeouts are bounded and sized from measurements.
- [ ] Each optimisation is verified with a load test against a baseline.

## Common mistakes

- **Optimising without a profile.** Effort goes to code that was never hot.
- **Measuring averages.** Users feel the tail; track p99 and p99.9.
- **Microbenchmark wins that vanish under real load.** Caches, GC and contention behave differently.
- **Unbounded concurrency.** More goroutines or threads often make latency worse.

## Summary

- Set a percentile target, find the saturated resource, profile, change one thing, measure.
- Flame graphs and continuous profiling show where time really goes.
- Most backend wins come from fewer round trips, fewer allocations, less contention and bounded I/O.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Brendan Gregg, *Systems Performance*, 2nd edition (Addison-Wesley, 2020), and his [USE method](https://www.brendangregg.com/usemethod.html) and [flame graphs](https://www.brendangregg.com/flamegraphs.html) pages.
- Bartłomiej Płotka, *Efficient Go* (O'Reilly, 2022).

### Watch

- Brendan Gregg, [Linux Systems Performance](https://www.usenix.org/conference/lisa19/presentation/gregg-linux) (USENIX LISA 2019).

### Reference

- [Go diagnostics](https://go.dev/doc/diagnostics), [async-profiler](https://github.com/async-profiler/async-profiler), [py-spy](https://github.com/benfred/py-spy), [Grafana Pyroscope](https://grafana.com/docs/pyroscope/latest/).

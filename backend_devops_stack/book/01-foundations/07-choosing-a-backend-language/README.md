# 1.7 Choosing a backend language

> Track: **Core** · Time: ~15 min · Prerequisites: [1.6 Concurrency, parallelism and async I/O](../06-concurrency-and-async-io/README.md)
>
> You will be able to: compare Go, Java and Kotlin, TypeScript on Node.js, Python, C# and Rust for a backend service, choose one for a team with stated reasons, and know the data structures and complexity you need in any of them.

## Why this matters

Language debates waste weeks, and the choice still matters: it decides how you hire, which libraries you get, how the service uses memory and threads, and how it behaves under load. The good news is that every mainstream option can run a large production system. The goal is a choice made for reasons you can write down, then one language learned properly.

## The essentials

### The mainstream options

| Language | Concurrency model | Strengths | Watch out for |
| --- | --- | --- | --- |
| Go | Goroutines and channels, preemptive scheduler | Fast startup, one static binary, simple language, strong standard library for networking | Verbose error handling; generics are recent and limited |
| Java / Kotlin (JVM) | Threads; virtual threads since Java 21; Kotlin coroutines | Mature ecosystem (Spring), excellent profiling and GC tuning, huge talent pool | Memory footprint and startup time (mitigated by GraalVM native images) |
| TypeScript on Node.js | Single-threaded event loop, async/await | One language front and back, fast iteration, npm | CPU-heavy work blocks the loop; dependency sprawl |
| Python | Threads limited by the GIL for CPU work (free-threaded builds are experimental as of 2026); asyncio | Fastest to write, data and ML libraries, readable | Slowest of the group for CPU work; needs care with async |
| C# (.NET) | Threads plus async/await | Fast runtime, very good tooling, ASP.NET Core | Ecosystem smaller outside Microsoft-centred shops |
| Rust | async with Tokio, or threads | Memory safety without GC, top performance | Steep learning curve, slower to write |

### How to decide

```mermaid
flowchart TD
  S[Choosing a language for a new service]:::note --> T{"Does the team already run<br/>a language in production?"}:::service
  T -->|"yes, and it fits the workload"| K[Keep it: hiring, tooling and runbooks exist]:::service
  T -->|"no, or it does not fit"| W{"What dominates the workload?"}:::service
  W -->|"I/O-bound APIs and glue"| A[Go, TypeScript, Java, C# or Python: pick by team skills]:::client
  W -->|"CPU-heavy or latency-critical"| B[Go, Java, C# or Rust]:::client
  W -->|"data science and ML close by"| C[Python, with hot paths in a faster language]:::client
  A --> R[Write the reasons in an ADR]:::data
  B --> R
  C --> R
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*What the team already runs well usually beats a small technical advantage; the workload only overrides it when it does not fit.*

Weigh, in roughly this order: what the team already knows and operates; the libraries you need (database drivers, cloud SDKs, the payment provider's SDK); the workload (I/O-bound APIs are fine in all of these, CPU-heavy work favours compiled languages); operational fit (memory per instance, cold start for serverless, container size); and hiring. Record the decision in an architecture decision record ([7.10](../../07-architecture/10-documenting-architecture/README.md)). A polyglot company is fine; a polyglot team of five usually is not.

### Data structures and complexity you need in any language

Most backend performance bugs are not about the language; they are an O(n²) loop over a list that grew, or a lookup in a list that should have been a hash map.

| Need | Structure | Typical cost |
| --- | --- | --- |
| Look up by key | Hash map / dictionary | O(1) average |
| Keep sorted, range queries | Balanced tree, sorted array with binary search | O(log n) |
| Process in order of arrival | Queue (deque) | O(1) push and pop |
| Always take the smallest or most urgent | Heap / priority queue | O(log n) push and pop |
| Membership test on huge sets, some false positives allowed | Bloom filter | O(k) |
| Relationships | Graph (adjacency lists), BFS and DFS | O(V + E) |

Big-O tells you how cost grows with input size: O(n) doubles when n doubles; O(n²) quadruples. Databases use the same ideas: an index is a B-tree (O(log n) lookup), a table scan is O(n). Spot an O(n²) pattern in review: a loop that calls `list.contains`, or a query inside a loop (the N+1 problem, [4.3](../../04-data/03-orms-and-data-access-patterns/README.md)).

## In practice

A comparison you can make for your own shortlist in an afternoon: write the same small endpoint (parse JSON, one database query, return JSON) in two candidate languages, containerise both, and measure under load.

```bash
# Image size and idle memory
docker images orders-go orders-py --format '{{.Repository}} {{.Size}}'
docker stats --no-stream orders-go orders-py
# Throughput and latency at a fixed rate (k6, hey or wrk)
hey -z 60s -q 200 -c 50 http://localhost:8080/orders/42
```

Write the numbers next to the softer criteria (team skills, libraries, hiring) in the ADR. The numbers rarely decide alone, but they end arguments based on folklore.

## Production checklist

- [ ] The language choice is recorded in an ADR with the reasons and the alternatives.
- [ ] Each service uses a supported language and runtime version with a known end-of-life date.
- [ ] The libraries the service depends on (drivers, SDKs) are mature in that language.
- [ ] The team has someone who can profile and debug the runtime under load.
- [ ] Hot code paths use the right data structure, and reviews look for O(n²) loops and N+1 queries.

## Common mistakes

- **Choosing for the benchmark.** A 20% faster framework does not matter when the database query takes 50 ms.
- **Rewriting to fix a design problem.** A service that is slow because of N+1 queries is slow in every language.
- **One new language per service.** Every language adds CI images, libraries, security patches and on-call knowledge.
- **Ignoring the runtime's concurrency model.** CPU work on the Node.js event loop, or blocking calls inside Python's asyncio, stalls every request ([1.6](../06-concurrency-and-async-io/README.md)).

## Summary

- Every mainstream language can run large production services; choose for team, libraries, workload and operations.
- Prefer the language the team already operates well; write the decision in an ADR.
- Know each runtime's concurrency model before you load it.
- Data structures and complexity matter more than the language: hash maps, trees, queues, heaps and graphs.
- Measure a small prototype instead of trusting folklore.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Aditya Bhargava, *Grokking Algorithms*, 2nd edition (Manning, 2024). Data structures and Big-O, explained visually.
- Alan A. A. Donovan and Brian W. Kernighan, *The Go Programming Language* (Addison-Wesley, 2015).
- Joshua Bloch, *Effective Java*, 3rd edition (Addison-Wesley, 2018).
- Luciano Ramalho, *Fluent Python*, 2nd edition (O'Reilly, 2022).

### Watch

- Rob Pike, "Concurrency Is Not Parallelism" (Heroku Waza, 2012), on the Go blog's [talks page](https://go.dev/talks/2012/waza.slide).

### Reference

- [A Tour of Go](https://go.dev/tour/), the [Node.js docs](https://nodejs.org/docs/latest/api/), the [Python tutorial](https://docs.python.org/3/tutorial/), [Microsoft Learn for .NET](https://learn.microsoft.com/dotnet/), [dev.java](https://dev.java/learn/).
- [Big-O cheat sheet](https://www.bigocheatsheet.com/) for common data structure costs.

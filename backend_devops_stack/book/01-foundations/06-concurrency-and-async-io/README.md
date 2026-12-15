# 1.6 Concurrency, parallelism and async I/O

> Track: **Core** · Time: ~20 min · Prerequisites: [1.2 Linux for backend engineers](../02-linux-for-backend-engineers/README.md)
>
> You will be able to: tell I/O-bound from CPU-bound work, choose between processes, threads and an event loop, size worker pools with Little's law, and spot a blocked event loop.

## Why this matters

A Node.js or Python asyncio service handles 2,000 requests per second until someone adds a synchronous password hash to the login path, and then every request on that instance stalls. A Java service with 200 threads queues requests because every thread waits on a slow database. Most backend performance incidents are concurrency incidents: work waiting for something, in the wrong place.

## The essentials

### Concurrency is not parallelism

**Concurrency** is structuring a program to deal with many things at once (many requests in progress). **Parallelism** is doing many things at the same instant (on several CPU cores). A single-threaded event loop is concurrent but not parallel.

### I/O-bound or CPU-bound

Most backend requests are **I/O-bound**: they spend most of their time waiting for a database, another service or the disk. A few are **CPU-bound**: image resizing, compression, password hashing, JSON encoding of huge payloads. The right model depends on which you have.

### Three models

```mermaid
flowchart TB
  subgraph Threads["Thread pool: one thread per request"]
    R1[Request 1]:::client -->|"thread blocks on DB"| T1[Thread 1]:::service
    R2[Request 2]:::client -->|"thread blocks on HTTP"| T2[Thread 2]:::service
    R3[Request 3]:::client -.->|"pool exhausted: waits"| Q[Queue]:::risk
  end
  subgraph Loop["Event loop: one thread, many tasks"]
    E1[Request A]:::client -->|"await DB"| EL[Event loop]:::service
    E2[Request B]:::client -->|"await HTTP"| EL
    EL -->|"OS notifies when I/O is ready"| OS[epoll or kqueue]:::infra
    CPU[CPU-heavy or blocking call]:::risk -.->|"stalls every task"| EL
  end
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Threads wait by blocking, so concurrency is capped by pool size; an event loop waits by yielding, so one blocking call freezes everything.*

| Model | How it works | Good at | Watch out for |
| --- | --- | --- | --- |
| Processes | Several OS processes, each with its own memory | CPU-bound work on several cores; isolation | Memory per process; no shared state |
| Threads | Several threads share one process's memory | Blocking I/O libraries; CPU work in languages without a global lock | Locks, races, memory per thread stack, pool exhaustion |
| Event loop (async I/O) | One thread runs many tasks; a task yields at each `await` while the OS waits on I/O | Many concurrent I/O-bound connections cheaply | Any blocking call stalls everyone |

Many runtimes combine them: Go multiplexes goroutines onto a few OS threads; Java 21 added virtual threads; Node.js runs an event loop plus a worker thread pool; Python web servers often run several processes, each with threads or an event loop. Python's global interpreter lock (GIL) means pure-Python CPU work does not run in parallel in threads of one process in the standard build (a free-threaded build exists since Python 3.13, as of 2026 still optional).

### The event-loop rule

In an event loop, code between two `await` points runs without interruption. If it takes 200 ms (a CPU-heavy loop, a synchronous database driver, `time.sleep`), no other request on that loop makes progress for 200 ms. Move CPU-bound work to a thread or process pool, and use async drivers for I/O.

### Little's law: sizing pools

For a stable system, **L = λ × W**: the average number of requests in the system equals the arrival rate times the average time each spends inside. At 500 requests per second with 40 ms each, there are on average 500 × 0.04 = 20 requests in flight. A thread pool of 8 would queue; a database pool of 20 is just enough on average, with no headroom for bursts or slow queries. The same law tells you that when latency doubles at constant traffic, concurrency doubles too, which is how a slow dependency exhausts pools.

### Shared state and races

Two threads that read-modify-write the same variable can lose updates. The fixes, in order of preference: do not share (pass messages, keep state in the database), use atomic operations or concurrent data structures, use locks (and keep critical sections short). The database has the same problem across processes: chapter 4.2 covers transactions and row locks.

### Backpressure

When work arrives faster than it can be done, something must give. Unbounded queues turn overload into ever-growing latency and memory, then a crash. Bound every queue and pool, and reject or shed work early when they are full (chapter 7.8).

## In practice

The blocked-loop bug and its fix, in Python asyncio:

```python
import asyncio, hashlib

def slow_hash(pw: bytes) -> bytes:          # CPU-bound: about 100 ms
    return hashlib.pbkdf2_hmac("sha256", pw, b"salt", 200_000)

async def login_bad(pw: bytes) -> bytes:
    return slow_hash(pw)                     # blocks the loop: every other request waits

async def login_good(pw: bytes) -> bytes:
    return await asyncio.to_thread(slow_hash, pw)   # runs in a worker thread
```

`hashlib` releases the GIL while hashing, so the thread version lets the loop keep serving. For pure-Python CPU work, use a process pool instead.

## Production checklist

- [ ] Each endpoint is known to be I/O-bound or CPU-bound, and runs in a model that fits.
- [ ] No blocking calls run on an event loop (check drivers and libraries).
- [ ] Thread, connection and worker pools are bounded and sized with Little's law plus headroom.
- [ ] Pool saturation (in-use versus max, wait time) is monitored.
- [ ] Every queue is bounded, with a defined behaviour when full.

## Common mistakes

- **A synchronous driver in an async service.** The service looks fine at low load and collapses at high load.
- **Unbounded thread pools.** Under a slow dependency they grow until memory runs out.
- **Pools sized by guess.** Size from rate × latency, then load-test (chapter 12.4).
- **Fixing races with sleeps.** Timing changes in production; use proper synchronisation or avoid shared state.

## Summary

- Concurrency is handling many things at once; parallelism is doing them at the same instant.
- I/O-bound work suits event loops or many cheap threads; CPU-bound work needs cores (processes, or threads where the runtime allows).
- In an event loop, any blocking call stalls every request on that loop.
- Little's law, L = λ × W, sizes pools and explains why slow dependencies exhaust them.
- Bound every queue and pool and decide what happens when it is full.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Dan Kegel, [The C10K problem](http://www.kegel.com/c10k.html) (1999 onwards). The historical case for event-driven servers.
- Bob Nystrom, [What Color is Your Function?](https://journal.stuffwithstuff.com/2015/02/01/what-color-is-your-function/) (2015). Why async code splits a codebase in two.
- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd ed. (O'Reilly, 2026). For races and concurrency control at the data layer.

### Watch

- Rob Pike, [Concurrency is not Parallelism](https://go.dev/blog/waza-talk) (Heroku Waza, 2012). Twenty-five minutes that make the distinction permanent.

### Reference

- Python, [asyncio documentation](https://docs.python.org/3/library/asyncio.html), especially "Developing with asyncio".
- Node.js, [Don't Block the Event Loop (or the Worker Pool)](https://nodejs.org/en/learn/asynchronous-work/dont-block-the-event-loop).
- Oracle, [Virtual Threads](https://docs.oracle.com/en/java/javase/21/core/virtual-threads.html) (Java 21).

# 14.4 Language tracks: Java and Spring, Go, Node.js, Python

> Track: **Deep** · Time: ~35 min · Prerequisites: [1.7 Choosing a backend language](../../01-foundations/07-choosing-a-backend-language/README.md), [3.1 Anatomy of a production service](../../03-backend-services/01-anatomy-of-a-production-service/README.md)
>
> You will be able to: map every production concern from this cookbook onto the idiomatic tools of Java with Spring Boot, Go, Node.js with TypeScript, or Python, write correct concurrent code in each runtime (goroutines, channels and contexts in Go; the event loop, microtasks and worker threads in Node.js; asyncio and sync versus async endpoints in FastAPI; virtual threads in Java), avoid each runtime's classic traps, and pick the next books and docs for the language you choose.

## Why this matters

The cookbook teaches concerns that every backend shares: configuration, HTTP APIs, data access, background jobs, observability, testing and packaging. Employers hire for a stack, though, and each ecosystem has its own idioms and traps. This chapter is a map: for each of the four most common backend stacks it lists the standard choices and the things that bite in production, so you can go deep in one without reinventing the cookbook.

## The essentials

### One service, four stacks

```mermaid
flowchart LR
  subgraph Concerns[Production concerns from the cookbook]
    H[HTTP API and validation]:::note
    D[Data access and migrations]:::note
    J[Background jobs]:::note
    O[Telemetry]:::note
    T[Tests]:::note
    P[Packaging]:::note
  end
  H -->|"Java"| JH[Spring Web or WebFlux,<br/>Bean Validation]:::service
  H -->|"Go"| GH[net/http with chi or Echo,<br/>struct validation]:::service
  H -->|"Node.js"| NH[Fastify or NestJS,<br/>Zod schemas]:::service
  H -->|"Python"| PH[FastAPI with Pydantic,<br/>or Django REST]:::service
  D -->|"migrations"| DM[Flyway, golang-migrate,<br/>Prisma or Drizzle, Alembic]:::data
  J -->|"jobs"| JM[Spring Batch or queue listeners,<br/>River, BullMQ, Celery or RQ]:::infra
  O -->|"all four"| OM[OpenTelemetry SDKs<br/>and auto-instrumentation]:::infra
  T -->|"tests"| TM[JUnit and Testcontainers, go test,<br/>Vitest, pytest]:::service
  P -->|"images"| PM[Jib or Buildpacks, distroless static binary,<br/>slim Node image, slim Python image]:::infra
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The concerns are the same everywhere; only the idiomatic libraries change, and OpenTelemetry and Testcontainers work across all four.*

### Java and Spring Boot

- **Concurrency**: thread per request, now cheap with **virtual threads** (Java 21 and later; enable with `spring.threads.virtual.enabled=true` in recent Spring Boot). Reactive WebFlux is for specialised streaming cases.
- **Strengths**: mature ecosystem, Spring Data, Spring Security, excellent profiling (JFR), strong typing.
- **Pitfalls**: JVM memory settings in containers (use `-XX:MaxRAMPercentage`), slow start-up (consider class data sharing or GraalVM native images), hidden magic in auto-configuration, `@Transactional` on private or self-invoked methods not working.

### Go

- **Concurrency**: goroutines and channels with `context.Context` for cancellation and deadlines everywhere.
- **Strengths**: single static binary, fast start-up, small images, a strong standard library, simple deployment.
- **Pitfalls**: goroutine leaks (always cancel contexts and close channels), ignored errors, nil maps and interfaces, data races (run tests with `-race`), and `GOMAXPROCS` in CPU-limited containers (Go 1.25 made it container-aware by default, as of December 2026).

### Node.js with TypeScript

- **Concurrency**: one event loop per process; never block it with CPU work or synchronous I/O. Use worker threads or separate services for CPU-heavy tasks, and run one process per core or rely on replicas.
- **Strengths**: one language front to back ([5.2](../../05-frontend-and-full-stack/02-api-contracts-and-typed-clients/README.md)), huge ecosystem, fast iteration.
- **Pitfalls**: unhandled promise rejections, dependency sprawl and supply-chain risk ([6.7](../../06-security/07-software-supply-chain/README.md)), event-loop lag under load (monitor it), and memory leaks from closures and caches.

### Python

- **Concurrency**: async with `asyncio` (FastAPI) or WSGI workers (Django, Flask with gunicorn). The GIL limits CPU parallelism in one process; use multiple processes, and watch the free-threaded builds that are maturing since Python 3.13.
- **Strengths**: fastest path for data and AI features ([8.4](../../08-system-design/04-ai-features-in-backend-services/README.md)), readable code, great libraries.
- **Pitfalls**: calling blocking libraries inside async handlers, slow cold starts with heavy imports, dependency pinning (use `uv` or Poetry lock files), and missing type checks (run mypy or pyright in CI).

### Concurrency in each runtime, in depth

[1.6](../../01-foundations/06-concurrency-and-async-io/README.md) gave the four patterns every runtime shares: bounded pools, bounded queues, semaphores, and deadlines with cancellation. Here is how each runtime spells them, and what goes wrong.

#### Go: goroutines, channels and context

A **goroutine** is a function running concurrently, started with `go f()`. It costs a few kilobytes of stack, so a server can hold hundreds of thousands; the Go runtime multiplexes them onto as many OS threads as `GOMAXPROCS` allows. A **channel** passes values between goroutines and synchronises them: a send on an unbuffered channel waits until a receiver takes the value, while a buffered channel of size n lets n sends proceed without a receiver, which makes it a bounded queue. `select` waits on several channel operations at once, which is how a goroutine listens for work and for cancellation at the same time.

**`context.Context`** carries a deadline and a cancellation signal down the call tree. Every function that does I/O takes `ctx` as its first argument, every blocking wait selects on `ctx.Done()`, and the HTTP server cancels the request's context when the client disconnects. For "run these N things with at most k at once, stop all of them on the first error", use `errgroup` from `golang.org/x/sync`:

```go
func fetchAll(ctx context.Context, skus []string) (map[string]float64, error) {
    g, ctx := errgroup.WithContext(ctx)   // ctx is cancelled when any task fails
    g.SetLimit(10)                         // at most 10 goroutines run at once
    var mu sync.Mutex
    prices := make(map[string]float64, len(skus))
    for _, sku := range skus {
        g.Go(func() error {               // loop variable is per-iteration since Go 1.22
            ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
            defer cancel()
            p, err := priceClient.Get(ctx, sku)
            if err != nil {
                return fmt.Errorf("price %s: %w", sku, err)
            }
            mu.Lock()
            prices[sku] = p
            mu.Unlock()
            return nil
        })
    }
    return prices, g.Wait()
}
```

The traps: a **goroutine leak**, where a goroutine blocks for ever on a channel nobody will read or write (always give it a way out through `ctx.Done()` or a closed channel; count goroutines in your metrics and watch for steady growth); writing to a shared map from several goroutines without a lock (run tests with `go test -race`, which finds most data races); and forgetting that closing a channel is the sender's job, never the receiver's.

#### Node.js: the event loop, microtasks and worker threads

Node.js runs your JavaScript on one thread. The event loop, implemented by libuv, cycles through phases: **timers** (`setTimeout`, `setInterval` callbacks that are due), pending system callbacks, **poll** (wait for I/O and run its callbacks), **check** (`setImmediate`) and close callbacks. Between each callback, Node drains two **microtask** queues: first `process.nextTick` callbacks, then promise callbacks (`.then`, and the continuation after each `await`).

```mermaid
flowchart LR
  T[Timers: due setTimeout callbacks]:::service -->|"after each callback: drain nextTick, then promises"| M((Microtasks)):::async
  M -->|"queues empty"| PO[Poll: I/O callbacks from the OS]:::service
  PO -->|"after each callback: drain microtasks"| M2((Microtasks)):::async
  M2 --> CH[Check: setImmediate callbacks]:::service
  CH --> CL[Close callbacks]:::service
  CL -->|"next loop iteration"| T
  PO -->|"fs, dns.lookup, crypto, zlib"| TP[libuv thread pool, 4 threads by default]:::infra
  TP -->|"result queued as a poll callback"| PO
  CPU[Long synchronous code or an endless promise chain]:::risk -.->|"no phase can run: the whole process stalls"| M
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef async fill:#FCE7F3,stroke:#BE185D,color:#831843
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Microtasks run to completion between every callback, so a long synchronous function, or microtasks that keep queueing more microtasks, starve timers and I/O alike.*

```javascript
setTimeout(() => console.log("timeout"), 0);
setImmediate(() => console.log("immediate"));
Promise.resolve().then(() => console.log("promise"));
process.nextTick(() => console.log("nextTick"));
console.log("sync");
// sync, nextTick, promise, then timeout and immediate
// (those two can come in either order when scheduled from the main module)
```

Two consequences matter in production. First, anything synchronous and slow blocks every request: `JSON.parse` of a 50 MB body, `crypto.pbkdf2Sync`, a regular expression with catastrophic backtracking on user input, a big synchronous loop. Measure it with `perf_hooks.monitorEventLoopDelay()` and alert on the p99 delay. Second, some "asynchronous" APIs (file system, `dns.lookup`, asynchronous `crypto` and `zlib`) run on libuv's small thread pool, four threads unless `UV_THREADPOOL_SIZE` says otherwise, so a burst of password hashes can queue behind each other while the event loop looks idle. Real CPU work goes to **worker threads**, through a pool (the Piscina library is a common choice) so you do not pay thread start-up per job. To limit concurrency in async code, use a small semaphore or a library such as `p-limit` instead of `Promise.all` over thousands of items, and pass an `AbortSignal` (for example `AbortSignal.timeout(2000)` to `fetch`) to give each call a deadline. Always handle promise rejections: an unhandled one crashes the process by default.

#### Python: asyncio, FastAPI, and when sync is fine

In asyncio, an `async def` function is a coroutine, `await` is the only place it yields, and a `Task` runs a coroutine concurrently on the event loop. Since Python 3.11, `asyncio.TaskGroup` gives structured concurrency (child tasks cannot outlive the block, and one failure cancels the rest) and `asyncio.timeout()` gives deadlines; `asyncio.Semaphore` and a bounded `asyncio.Queue` give the other two patterns (see the example in [1.6](../../01-foundations/06-concurrency-and-async-io/README.md)).

FastAPI accepts both kinds of endpoint, and the difference is where they run:

```python
@app.get("/report/{id}")
def report_sync(id: int):                     # plain def: runs in a thread pool (40 threads by default)
    return legacy_client.fetch(id)            # blocking library is fine here

@app.get("/orders/{id}")
async def order_async(id: int):               # async def: runs on the event loop
    return await db.fetch_one(QUERY, id)      # must use an async driver

@app.get("/broken/{id}")
async def broken(id: int):
    return requests.get(f"{URL}/{id}").json() # blocking call on the loop: stalls every request
```

**Sync is fine** when your libraries are blocking and concurrency per process is modest: a Django or Flask app under gunicorn with a few worker processes and threads serves most business applications well, and is simpler to debug. Choose async when one process must hold many slow connections at once (streaming, websockets, fan-out to several APIs per request, LLM calls that take seconds), and then make sure every library on the request path is async. CPU-bound work still needs processes (`ProcessPoolExecutor`, or a job queue), because the GIL lets one thread run Python bytecode at a time in the standard build; the free-threaded build, officially supported but optional since Python 3.14 (as of December 2026), removes that limit for code and libraries that support it.

#### Java: virtual threads

Java keeps thread-per-request code and makes threads cheap: a **virtual thread** (Java 21) parks when it blocks on I/O and frees its carrier OS thread, so blocking code scales like async code without colouring functions. The remaining traps are pinning (before Java 24, blocking inside a `synchronized` block pinned the carrier thread; prefer `ReentrantLock` on older versions) and pools: with virtual threads you no longer size a thread pool, but you must still bound access to the database with its connection pool or a semaphore. Structured concurrency (`StructuredTaskScope`) has been a preview API through recent JDK releases; check its status in yours before relying on it.

## In practice

The same health and readiness endpoint, idiomatically, in Go and Python:

```go
mux.HandleFunc("GET /readyz", func(w http.ResponseWriter, r *http.Request) {
    ctx, cancel := context.WithTimeout(r.Context(), 500*time.Millisecond)
    defer cancel()
    if err := db.PingContext(ctx); err != nil {
        http.Error(w, "db unavailable", http.StatusServiceUnavailable)
        return
    }
    w.WriteHeader(http.StatusOK)
})
```

```python
@app.get("/readyz")
async def readyz():
    try:
        async with asyncio.timeout(0.5):
            await pool.execute("SELECT 1")
    except Exception:
        raise HTTPException(status_code=503, detail="db unavailable")
    return {"status": "ok"}
```

Both bound the dependency check with a timeout, so a slow database makes the pod unready instead of hanging the probe ([3.1](../../03-backend-services/01-anatomy-of-a-production-service/README.md)).

## Production checklist

- [ ] The service uses the ecosystem's standard choices for HTTP, data, jobs and tests unless there is a written reason.
- [ ] The runtime is configured for containers (memory limits, CPU, worker counts).
- [ ] Concurrency hazards are tested: race detector in Go, event-loop lag in Node.js, blocking calls in async Python, thread pools in Java.
- [ ] Dependencies are locked, scanned and updated automatically.
- [ ] OpenTelemetry instrumentation and structured logging are on from the first commit.
- [ ] Go: every goroutine has an exit path through a context or a closed channel, goroutine count is a metric, CI runs `-race`.
- [ ] Node.js: event-loop delay p99 is monitored and alerted; CPU work runs in a worker pool; unhandled rejections fail loudly.
- [ ] Python: no blocking library is called from an `async def` endpoint; CPU work runs in processes or a job queue.

## Common mistakes

- **Fighting the language's model.** Blocking the Node.js event loop or ignoring Go contexts.
- **Framework magic without understanding.** Spring proxies and FastAPI dependency injection have rules; learn them.
- **Default container settings.** Wrong memory or worker counts cause OOM kills or idle cores.
- **`Promise.all` or one goroutine per item over thousands of items.** The downstream sees thousands of simultaneous calls; bound the fan-out.
- **`requests` or a sync database driver inside `async def`.** Use `def` for blocking code, or an async library.
- **Recursive microtasks in Node.js.** A promise loop that never yields starves timers and I/O as surely as a CPU loop.
- **Picking a language for hype.** Team skills and ecosystem fit matter more ([1.7](../../01-foundations/07-choosing-a-backend-language/README.md)).

## Summary

- Production concerns are universal; each stack has idiomatic tools for them.
- Know your runtime's concurrency model and its classic pitfalls.
- Configure the runtime for containers and instrument from day one.
- Go: goroutines plus channels and `select`, `context` for deadlines and cancellation, `errgroup` with a limit for bounded fan-out, `-race` in CI.
- Node.js: one thread; microtasks drain between callbacks; the libuv pool handles some I/O; CPU work belongs in worker threads.
- Python: `async def` runs on the loop and must not block; `def` endpoints run in a thread pool; sync stacks are fine for modest concurrency.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Mark Heckler, *Spring Boot: Up and Running* (O'Reilly, 2021), and the [Spring Boot reference](https://docs.spring.io/spring-boot/index.html).
- Jon Bodner, *Learning Go*, 2nd edition (O'Reilly, 2024).
- Luciano Ramalho, *Fluent Python*, 2nd edition (O'Reilly, 2022).
- [Node.js learn guides](https://nodejs.org/en/learn), including "Don't block the event loop" and "The Node.js event loop".
- Katherine Cox-Buday, *Concurrency in Go* (O'Reilly, 2017).
- Mario Casciaro and Luciano Mammino, *Node.js Design Patterns*, 4th edition (Packt).

### Watch

- Rob Pike, [Concurrency is not parallelism](https://go.dev/blog/waza-talk) (Heroku Waza).

### Reference

- [FastAPI: concurrency and async/await](https://fastapi.tiangolo.com/async/), [errgroup](https://pkg.go.dev/golang.org/x/sync/errgroup), [Python asyncio task groups](https://docs.python.org/3/library/asyncio-task.html#task-groups), [JEP 444: virtual threads](https://openjdk.org/jeps/444).
- [FastAPI](https://fastapi.tiangolo.com/), [Fastify](https://fastify.dev/docs/latest/), [Go standard library](https://pkg.go.dev/std), [Testcontainers](https://testcontainers.com/).

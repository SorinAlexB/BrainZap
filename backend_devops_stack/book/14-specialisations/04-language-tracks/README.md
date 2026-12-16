# 14.4 Language tracks: Java and Spring, Go, Node.js, Python

> Track: **Deep** · Time: ~20 min · Prerequisites: [1.7 Choosing a backend language](../../01-foundations/07-choosing-a-backend-language/README.md), [3.1 Anatomy of a production service](../../03-backend-services/01-anatomy-of-a-production-service/README.md)
>
> You will be able to: map every production concern from this cookbook onto the idiomatic tools of Java with Spring Boot, Go, Node.js with TypeScript, or Python, know each runtime's concurrency model and pitfalls, and pick the next books and docs for the language you choose.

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

## Common mistakes

- **Fighting the language's model.** Blocking the Node.js event loop or ignoring Go contexts.
- **Framework magic without understanding.** Spring proxies and FastAPI dependency injection have rules; learn them.
- **Default container settings.** Wrong memory or worker counts cause OOM kills or idle cores.
- **Picking a language for hype.** Team skills and ecosystem fit matter more ([1.7](../../01-foundations/07-choosing-a-backend-language/README.md)).

## Summary

- Production concerns are universal; each stack has idiomatic tools for them.
- Know your runtime's concurrency model and its classic pitfalls.
- Configure the runtime for containers and instrument from day one.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Mark Heckler, *Spring Boot: Up and Running* (O'Reilly, 2021), and the [Spring Boot reference](https://docs.spring.io/spring-boot/index.html).
- Jon Bodner, *Learning Go*, 2nd edition (O'Reilly, 2024).
- Luciano Ramalho, *Fluent Python*, 2nd edition (O'Reilly, 2022).
- [Node.js learn guides](https://nodejs.org/en/learn), including "Don't block the event loop".

### Watch

- Rob Pike, [Concurrency is not parallelism](https://go.dev/blog/waza-talk) (Heroku Waza).

### Reference

- [FastAPI](https://fastapi.tiangolo.com/), [Fastify](https://fastify.dev/docs/latest/), [Go standard library](https://pkg.go.dev/std), [Testcontainers](https://testcontainers.com/).

# 3.1 Anatomy of a production service

> Track: **Core** · Time: ~35 min · Prerequisites: [1.2 Linux for backend engineers](../../01-foundations/02-linux-for-backend-engineers/README.md), [1.3 Concurrency, parallelism and async I/O](../../01-foundations/03-concurrency-and-async-io/README.md)
>
> You will be able to: structure a service so that it configures itself from the environment, reports liveness and readiness correctly, logs in a structured way, and starts and stops without dropping requests.

## Why this matters

The code that handles business requests is usually a small part of what makes a service run well. The rest (configuration, health checks, startup and shutdown, logging, dependency handling) decides whether deploys are invisible to users, whether the orchestrator restarts the right things, and whether on-call can understand what happened. Getting these right once, in a template every service copies, pays off for years.

## The essentials

### The twelve-factor ideas that still matter

The Twelve-Factor App (Heroku, 2011) is a list of conventions for services that run well on modern platforms. The ones that matter most today:

| Factor | In practice |
| --- | --- |
| One codebase, many deploys | The same build artifact goes to staging and production |
| Config in the environment | Anything that differs between deploys (URLs, credentials, flags) comes from environment variables or mounted files, never from code |
| Backing services as attached resources | The database is a URL; swapping it needs no code change |
| Build, release, run | Build an immutable artifact once; combine with config to release; run |
| Stateless processes | No local state that must survive a restart; sessions and files go to a database or object storage |
| Disposability | Fast startup, graceful shutdown on SIGTERM |
| Dev/prod parity | Same backing services locally (containers make this easy) |
| Logs as event streams | Write to stdout; the platform collects and ships |

### Configuration

Validate configuration at startup and fail fast with a clear message if something is missing. Keep secrets separate from ordinary config (chapter 7.3). Log the effective non-secret config at startup; it saves hours in incidents.

### Health checks: liveness and readiness

| Probe | Question | On failure | What to check |
| --- | --- | --- | --- |
| Liveness | Is this process stuck beyond repair? | Restart it | Only the process itself (can it serve a trivial request?) |
| Readiness | Should this instance receive traffic now? | Remove from load balancer, do not restart | Started up, not draining, critical local resources ready |
| Startup | Has it finished starting? | Wait longer | Used for slow starters so liveness does not kill them |

Never put a shared dependency (the database) in the liveness check: when the database blips, every instance restarts at once and makes things worse. Be careful even in readiness: if all instances go unready together, the load balancer has nothing to send to.

### Graceful startup and shutdown

```mermaid
sequenceDiagram
  participant O as Orchestrator
  participant S as Service
  participant LB as Load balancer
  O->>S: start
  S->>S: load config, open pools, warm up
  S-->>LB: readiness OK
  Note over S: serving
  O->>S: SIGTERM
  S-->>LB: readiness fails (draining)
  S->>S: finish in-flight requests, stop consumers
  S->>S: close pools, flush logs
  S->>O: exit 0 (before grace period ends)
```

Load balancers take a few seconds to notice an instance is going away. A common pattern is to keep serving for a short delay after SIGTERM while failing readiness, then stop accepting new connections, then drain.

### Structured logs

Log one JSON object per event with consistent fields: timestamp, level, message, service, version, request ID or trace ID, and the relevant identifiers (order ID, user ID). Never log secrets, tokens, passwords or full card numbers. Chapter 13.1 connects logs to metrics and traces.

### Request context

Every incoming request gets an ID (or a trace context from the caller, via the W3C `traceparent` header). Pass it to every log line and every outgoing call. Without it, you cannot follow one failing request through ten services.

## In practice

A minimal skeleton in Go-like pseudocode, the same shape in any language:

```go
cfg := mustLoadConfigFromEnv()          // fail fast if DATABASE_URL etc. are missing
db := openPool(cfg.DatabaseURL, cfg.MaxConns)
srv := httpServer(cfg.Port, routes(db)) // /healthz (liveness), /readyz (readiness)

go srv.ListenAndServe()
ready.Store(true)

<-sigterm
ready.Store(false)                      // load balancer stops sending new requests
time.Sleep(5 * time.Second)             // let it notice
srv.Shutdown(ctxWithTimeout(20 * time.Second)) // finish in-flight requests
db.Close()
```

## Production checklist

- [ ] All config comes from the environment or mounted files and is validated at startup.
- [ ] Liveness checks only the process; readiness reflects whether this instance should get traffic.
- [ ] SIGTERM triggers drain then exit, well within the grace period.
- [ ] Logs are structured JSON on stdout with request or trace IDs, and no secrets.
- [ ] The service is stateless; restarting any instance loses nothing.
- [ ] Version and build information are exposed (a log line at startup and an endpoint or metric).

## Common mistakes

- **Database checks in liveness.** A database hiccup restarts the whole fleet.
- **Exiting immediately on SIGTERM.** In-flight requests fail on every deploy.
- **Config baked into the image.** You need a rebuild to change a URL, and secrets end up in registries.
- **Local state.** Uploaded files written to local disk disappear on the next deploy.
- **Free-text logs.** You cannot query "all errors for order 123 in the last hour".

## Summary

- Config from the environment, validated at startup; one artifact for every environment.
- Liveness means "restart me"; readiness means "send me traffic". Keep shared dependencies out of liveness.
- On SIGTERM: fail readiness, wait briefly, drain, close, exit.
- Structured logs with request or trace IDs, and no secrets.
- Stateless processes make scaling and restarts boring.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Adam Wiggins, [The Twelve-Factor App](https://12factor.net/) (2011). Short; read it all.
- Susan J. Fowler, *Production-Ready Microservices* (O'Reilly, 2016), chapters on stability and reliability.
- Michael T. Nygard, *Release It!*, 2nd ed. (Pragmatic Bookshelf, 2018), part on stability patterns.

### Watch

- [CNCF YouTube channel](https://www.youtube.com/@cncf): every KubeCon talk is published here. Search it for "graceful shutdown" and "probes" for practitioner talks on exactly these problems.

### Reference

- Kubernetes, [Configure Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/).
- W3C, [Trace Context](https://www.w3.org/TR/trace-context/) (the `traceparent` header).

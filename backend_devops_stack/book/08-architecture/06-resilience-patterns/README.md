# 8.6 Resilience: timeouts, retries, circuit breakers, load shedding

> Track: **Core** · Time: ~45 min · Prerequisites: [8.4 Communication between services](../04-communication-between-services/README.md), [1.3 Concurrency, parallelism and async I/O](../../01-foundations/03-concurrency-and-async-io/README.md)
>
> You will be able to: set timeouts from latency data, retry safely with exponential backoff, jitter and budgets, stop cascading failures with circuit breakers and bulkheads, and protect a service from overload with rate limiting and load shedding.

## Why this matters

In distributed systems the usual failure is not "down" but "slow". A dependency that takes 10 s instead of 50 ms holds threads, connections and memory in every caller; the callers slow down; their callers time out and retry; the extra load makes the dependency slower still. This is a cascading failure, and it is how a problem in one small service takes down a whole site. The patterns in this chapter exist to stop that chain.

## The essentials

### Timeouts on everything

Every network call needs a timeout: connect timeout (short, around a second) and request timeout (from the dependency's latency distribution, for example a bit above its p99.9 under normal load). Without one, a hung dependency holds resources forever. Prefer **deadlines** that propagate: if the user-facing request has 2 s left, a downstream call should not wait 5 s (gRPC propagates deadlines natively, chapter 3.3).

### Retries, done safely

Retry only:

- **transient** failures (timeouts, connection resets, 503, 429), never 400-class client errors;
- **idempotent** operations, or with idempotency keys (chapter 3.2);
- with **exponential backoff and jitter**: wait `random(0, min(cap, base × 2^attempt))` ("full jitter"), so retries from many clients do not arrive in synchronised waves;
- a **small number of times** (often 2 or 3), and respecting `Retry-After`.

Retries multiply load exactly when the dependency is struggling. If each of three layers retries 3 times, one user request can become 3³ = 27 calls at the bottom. Retry at one layer (usually the one closest to the user, or the client library), and use a **retry budget**: allow retries only while they are under, say, 10% of normal requests.

### Circuit breakers

A circuit breaker wraps calls to a dependency and tracks failures.

```mermaid
stateDiagram-v2
  [*] --> Closed
  Closed --> Open: failure rate over threshold
  Open --> HalfOpen: after cool-down
  HalfOpen --> Closed: trial calls succeed
  HalfOpen --> Open: trial call fails
```

When **open**, calls fail immediately (or return a fallback) instead of waiting for timeouts. This frees the caller's resources and gives the dependency room to recover. Pair it with a **fallback** where one exists: cached data, a default, a degraded feature ("recommendations unavailable"), or a clear error.

### Bulkheads

Isolate resources so one failing dependency cannot consume everything: a separate connection pool or concurrency limit per dependency, separate thread pools for critical and non-critical work, separate deployments for different customer tiers. Named after the watertight compartments of a ship.

### Rate limiting

Protect your service and share capacity fairly. The **token bucket** is the common algorithm: a bucket holds up to B tokens and refills at R per second; each request takes one; when empty, reject with 429 and `Retry-After`. Rate-limit per API key or user, per IP for anonymous traffic, and globally. In a fleet, use a shared store (Redis) or approximate limits per instance.

### Load shedding and admission control

When a service is overloaded, serving everyone slowly means serving nobody: requests time out at the client after the server did the work anyway. It is better to reject excess requests early and cheaply (503 or 429) so the rest succeed. Techniques: bounded queues with short queue timeouts, concurrency limits (adaptive limits adjust automatically from observed latency), dropping requests whose client deadline has already passed, prioritising critical traffic (checkout over recommendations).

### Graceful degradation

Decide in advance which features can be switched off under stress, and make them switchable (feature flags, chapter 11.6). A shop that shows products without personalised recommendations is far better than a shop that shows an error page.

### Test it: chaos engineering

You do not know whether these mechanisms work until a dependency fails. Inject failures deliberately in a controlled way (latency, errors, killed instances), starting in staging and with a small blast radius, and verify the system degrades as designed. This is the practice Netflix popularised with Chaos Monkey.

## In practice

```python
import random, time

def call_with_retries(fn, attempts=3, base=0.1, cap=2.0, budget=None):
    for attempt in range(attempts):
        try:
            return fn(timeout=0.5)                       # always a timeout
        except TransientError:
            last = attempt == attempts - 1
            if last or (budget and not budget.allow_retry()):
                raise
            time.sleep(random.uniform(0, min(cap, base * 2 ** attempt)))  # full jitter
```

In production, use a maintained library or your service mesh instead of hand-rolling: resilience4j (Java), Polly (.NET), `tenacity` (Python), `cockatiel` (Node.js), or Envoy and Istio policies (chapter 8.8).

## Production checklist

- [ ] Every outbound call has connect and request timeouts, derived from measured latency.
- [ ] Deadlines propagate across service hops.
- [ ] Retries only for transient errors on idempotent operations, with exponential backoff, jitter, a low cap and a retry budget; only one layer retries.
- [ ] Circuit breakers guard each critical dependency, with defined fallbacks.
- [ ] Separate pools or concurrency limits per dependency (bulkheads).
- [ ] Public endpoints are rate-limited and return 429 with Retry-After.
- [ ] The service sheds load early when saturated, and prioritises critical traffic.
- [ ] Failure injection tests have verified the behaviour.

## Common mistakes

- **No timeout, or a 60 s default.** One hung dependency exhausts every worker.
- **Retries at every layer.** A small blip becomes a retry storm with multiplied load.
- **Retries without jitter.** Synchronised waves hit the recovering dependency.
- **Retrying non-idempotent calls.** Duplicate payments.
- **Accepting all work under overload.** Everything times out; goodput drops to zero.

## Summary

- Slow dependencies cause cascading failures; timeouts and deadlines are the first defence.
- Retry only transient failures of idempotent calls, with exponential backoff, full jitter, a cap and a budget, at one layer.
- Circuit breakers fail fast and give dependencies room to recover; bulkheads keep failures contained.
- Rate limiting shares capacity; load shedding rejects early so admitted work succeeds.
- Plan degraded modes and test all of it with failure injection.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Michael T. Nygard, *Release It!*, 2nd ed. (Pragmatic Bookshelf, 2018). The origin of circuit breakers and bulkheads as software patterns; the stability anti-patterns chapter alone is worth it.
- Marc Brooker, [Timeouts, retries, and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) (Amazon Builders' Library), and [Exponential Backoff And Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/) (AWS Architecture Blog, 2015).
- David Yanacek, [Using load shedding to avoid overload](https://builder.aws.com/content/3Eun1EEyX6p2e3VYNyRLSJzLuMV/using-load-shedding-to-avoid-overload) (Amazon Builders' Library).
- Google SRE book, chapters 21 [Handling Overload](https://sre.google/sre-book/handling-overload/) and 22 [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/).
- Martin Fowler, [CircuitBreaker](https://martinfowler.com/bliki/CircuitBreaker.html) (2014).
- Casey Rosenthal and Nora Jones, *Chaos Engineering* (O'Reilly, 2020), and [Principles of Chaos Engineering](https://principlesofchaos.org/).

### Watch

- Josh Evans, [Mastering Chaos: A Netflix Guide to Microservices](https://www.infoq.com/presentations/netflix-chaos-MicroServices/) (QCon San Francisco, 2016): cascading failures, fallbacks and chaos testing at Netflix.

### Reference

- [resilience4j documentation](https://resilience4j.readme.io/) (circuit breaker, bulkhead, rate limiter, retry).
- Envoy, [Circuit breaking](https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/circuit_breaking).

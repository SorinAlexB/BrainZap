# 2.4 Error handling and debugging

> Track: **Core** · Time: ~20 min · Prerequisites: [2.2 Design principles: SOLID, coupling and cohesion](../02-design-principles/README.md)
>
> You will be able to: separate expected domain errors from unexpected failures, handle each error once at the right layer, map errors to HTTP responses without leaking internals, and debug a production problem with a repeatable method.

## Why this matters

Most outages are not caused by the happy path. They come from the error that was swallowed (`except: pass`), logged five times at five layers, retried when it should not have been, or returned to the user as a stack trace with a database hostname in it. And when something does break, the difference between a ten-minute and a ten-hour fix is usually method, not genius.

## The essentials

### Two kinds of errors

| Kind | Examples | What to do |
| --- | --- | --- |
| **Expected (domain) errors** | Card declined, item out of stock, invalid input, not found | Part of the API. Model them explicitly (typed errors, result types), return a clear response, do not page anyone |
| **Unexpected failures** | Bug, null dereference, database down, timeout | Fail the request, log once with context, raise a metric, alert if it persists |

Transient failures (timeouts, 503s, connection resets) are a subset of unexpected failures that may succeed on retry, but only if the operation is idempotent ([7.8](../../07-architecture/08-resilience-patterns/README.md)).

### Handle once, at the right layer

```mermaid
flowchart TB
  REQ[HTTP request]:::client --> MW[Error middleware: map to status, log once, add request id]:::service
  MW --> H[Handler]:::service
  H --> UC[Use case]:::service
  UC --> REPO[Repository / client]:::data
  REPO -->|"DB timeout: wrap with context, re-raise"| UC
  UC -->|"OutOfStock: domain error"| H
  H -->|"raise"| MW
  MW -->|"409 problem+json, no stack trace"| REQ
  MW -->|"500 + log with stack and request id"| LOG[(Logs and error tracker)]:::infra
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*Lower layers add context and pass errors up; one boundary decides the response and logs the failure exactly once.*

Rules that follow:

- **Do not swallow.** Every `catch` either handles the error (recovers, falls back, returns a domain result) or adds context and re-throws.
- **Wrap with context** at boundaries: `raise OrderSaveError(order_id) from e` (Python), `fmt.Errorf("save order %s: %w", id, err)` (Go).
- **Log once**, at the boundary that decides the outcome. Logging at every layer produces five copies and no extra information.
- **Fail fast** on bad configuration at startup, not on the first request at 3 a.m.

### Errors in APIs

Return a stable, documented error body. RFC 9457 *Problem Details for HTTP APIs* (`application/problem+json`) gives a standard shape: `type`, `title`, `status`, `detail`, `instance`. Map domain errors to 4xx (400 invalid, 404 not found, 409 conflict, 422 unprocessable), unexpected ones to 500 or 503. Never include stack traces, SQL or internal hostnames; include a request id the user can quote to support ([3.2](../../03-backend-services/02-http-api-design/README.md)).

### Debugging: a method

1. **Reproduce** it, or find the exact failing requests in logs and traces (request id).
2. **Read the actual error**, the whole stack trace, and the first error, not the last.
3. **Form one hypothesis** and a test that would disprove it.
4. **Bisect**: halve the search space each step. In code history, `git bisect` finds the commit that introduced a bug in log₂(n) steps. In a system, bisect the request path: did the request reach the service, the database, the queue?
5. **Change one thing at a time**, and write down what you tried.
6. **Fix the cause, add a regression test**, then look for the same bug elsewhere.

What changed recently is the best first question: most production failures follow a deploy, a config change or a traffic shift.

## In practice

A Go error path with wrapping and one boundary:

```go
var ErrOutOfStock = errors.New("out of stock")

func (s *Service) PlaceOrder(ctx context.Context, cmd PlaceOrder) (*Order, error) {
    if err := s.stock.Reserve(ctx, cmd.Items); err != nil {
        if errors.Is(err, ErrOutOfStock) {
            return nil, err                                   // domain error, pass through
        }
        return nil, fmt.Errorf("reserve stock for %s: %w", cmd.RequestID, err)
    }
    // ...
}

func writeError(w http.ResponseWriter, r *http.Request, err error) {
    switch {
    case errors.Is(err, ErrOutOfStock):
        problem(w, 409, "out-of-stock", "One or more items are out of stock")
    default:
        slog.ErrorContext(r.Context(), "request failed", "err", err, "request_id", requestID(r))
        problem(w, 500, "internal", "Something went wrong. Quote request id "+requestID(r))
    }
}
```

And `git bisect` to find the commit that broke a test:

```bash
git bisect start
git bisect bad HEAD
git bisect good v1.8.0
git bisect run go test ./orders/...   # git checks out and tests each midpoint for you
git bisect reset
```

## Production checklist

- [ ] Domain errors are explicit types and map to documented 4xx responses.
- [ ] One error boundary per entry point (HTTP, consumer, job) logs unexpected errors once, with request id and stack.
- [ ] No empty `catch` blocks; linters flag them.
- [ ] Error responses never contain stack traces, SQL or internal hostnames.
- [ ] Errors are tracked and grouped (an error tracker or error-rate metrics), with alerts on new or rising errors.
- [ ] Every fixed bug gets a regression test.

## Common mistakes

- **Swallowing exceptions.** The request "succeeds", the data is wrong, and nobody knows why.
- **Log and re-throw at every layer.** One failure, five log lines, and the important one lost.
- **Retrying non-idempotent operations.** A retried "charge card" charges twice.
- **Exceptions for control flow** in hot paths. Expected outcomes are return values.
- **Debugging by random change.** Without a hypothesis, each change adds noise.

## Summary

- Separate expected domain errors from unexpected failures and treat them differently.
- Add context as errors travel up; handle and log once at the boundary.
- Use problem+json for API errors, with a request id and no internals.
- Debug with a method: reproduce, read, hypothesise, bisect, change one thing.
- Fix the cause and add a regression test.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- David J. Agans, *Debugging: The 9 Indispensable Rules for Finding Even the Most Elusive Software and Hardware Problems* (AMACOM, 2002).
- Andreas Zeller, [*The Debugging Book*](https://www.debuggingbook.org/), free online, on systematic and automated debugging.
- Go blog, [Working with Errors in Go 1.13](https://go.dev/blog/go1.13-errors), on wrapping with `%w`, `errors.Is` and `errors.As`.

### Watch

- Bryan Cantrill, "Debugging Under Fire: Keep your Head when Systems have Lost their Mind" (GOTO Chicago 2017).

### Reference

- RFC 9457, [Problem Details for HTTP APIs](https://www.rfc-editor.org/rfc/rfc9457).
- Git, [git-bisect documentation](https://git-scm.com/docs/git-bisect).

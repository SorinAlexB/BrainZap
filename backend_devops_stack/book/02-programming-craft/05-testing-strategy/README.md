# 2.5 Testing strategy for backend services

> Track: **Core** · Time: ~15 min · Prerequisites: [4.2 Relational databases in production](../../04-data/02-postgres-in-production/README.md)
>
> You will be able to: design a fast test suite with the right mix of unit, integration and end-to-end tests, test against real dependencies in containers, use contract tests between services, and keep tests reliable.

## Why this matters

Backend bugs that reach production are rarely in pure functions. They hide in SQL that works on SQLite but not PostgreSQL, in serialisation between services, in transactions under concurrency, in migrations. A suite of a thousand mocked unit tests can be green while the service cannot start. A good suite tests the seams with real dependencies and stays fast enough that people run it on every change.

## The essentials

### The test portfolio

```mermaid
flowchart TB
  E2E["End-to-end: a handful of critical journeys<br/>slow, whole system"]:::client
  INT["Integration: real DB, queue, HTTP<br/>the bulk of backend tests"]:::service
  UNIT["Unit: pure rules such as pricing, state machines<br/>many, milliseconds each"]:::service
  CT["Contract tests at service boundaries"]:::infra
  E2E -->|"each journey relies on"| INT
  INT -->|"builds on"| UNIT
  INT -->|"checked against consumers by"| CT
  E2E -.->|"too many: slow, flaky CI"| Risk[Ignored red builds]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*For a typical backend, integration tests against real dependencies give the most confidence per test; unit tests guard pure rules and only a few journeys run end to end.*

The classic test pyramid says many unit tests, fewer integration tests, very few end-to-end tests. For typical backends, where most logic is "validate, read, write, call", integration tests that exercise a real database give the best value per test. Keep pure business rules (pricing, state machines) under unit tests, keep end-to-end tests for a handful of critical user journeys.

### Test against real dependencies

Mocks of your own database layer test your assumptions, not the database. Run the real thing in a container: Testcontainers (available for Java, Go, Python, Node.js, .NET and others) starts PostgreSQL, Kafka or Redis per test run and throws it away afterwards. Use the same major version as production. Isolate tests with a transaction per test that rolls back, or a fresh schema per worker.

Mock what you do not own and cannot run: third-party APIs (payment providers, email). Even there, prefer a fake server (WireMock, a local stub) at the HTTP level over mocking your client library.

### Contract tests between services

When service A calls service B, a change in B can break A even though both test suites pass. **Consumer-driven contract tests** (Pact is the best-known tool) let A record the requests it makes and the responses it relies on; B's pipeline verifies it still satisfies every consumer's contract before deploying. For gRPC and OpenAPI, schema breaking-change checks (chapter 3.2, 3.3) cover much of the same ground.

### What to test that is easy to forget

- **Migrations**: run every migration against a copy of a realistic schema in CI; test rollback steps if you have them.
- **Concurrency**: two requests at once against the lost-update paths (chapter 4.6) and idempotency keys (chapter 3.2).
- **Failure paths**: timeouts and 5xx from dependencies, a full queue, a duplicate message.
- **Configuration**: the service starts with production-like config (missing variables fail fast).
- **Authorisation**: user A cannot read user B's data. Write these tests explicitly (chapter 6.2).

### Flaky tests

A test that sometimes fails destroys trust in the whole suite. Common causes: shared state between tests, dependence on wall-clock time or ordering, real network calls, `sleep`-based waits. Fix or quarantine immediately; track flakiness as a metric.

### Speed

Target a CI run of under 10 minutes. Run tests in parallel with isolated databases, reuse containers across a test session, and keep end-to-end tests few.

### Beyond tests

Some confidence only comes from production: canary releases (chapter 9.5), synthetic checks (chapter 12.1), and load tests (chapter 12.4).

## In practice

A Testcontainers integration test in Python with pytest:

```python
import pytest
from testcontainers.postgres import PostgresContainer
from orders.app import create_app      # your service factory
from orders.migrate import run_migrations

@pytest.fixture(scope="session")
def pg():
    with PostgresContainer("postgres:17") as c:
        run_migrations(c.get_connection_url())
        yield c

def test_create_order_is_idempotent(pg):
    client = create_app(database_url=pg.get_connection_url()).test_client()
    body = {"sku": "SKU-42", "qty": 1}
    h = {"Idempotency-Key": "k-1"}
    r1 = client.post("/orders", json=body, headers=h)
    r2 = client.post("/orders", json=body, headers=h)
    assert r1.status_code == 201
    assert r2.json() == r1.json()          # replayed, not created twice
```

## Production checklist

- [ ] Integration tests run against the same database engine and major version as production.
- [ ] Business rules have fast unit tests; a few critical journeys have end-to-end tests.
- [ ] Service-to-service APIs have contract tests or schema breaking-change checks in CI.
- [ ] Migrations run in CI on every change.
- [ ] Concurrency, failure-path and authorisation tests exist for critical paths.
- [ ] Flaky tests are tracked and fixed or quarantined within days.
- [ ] The full CI test run takes under 10 minutes.

## Common mistakes

- **Testing against SQLite or an in-memory fake when production runs PostgreSQL.** Different SQL, locking and types.
- **Mocking everything.** The tests pass and verify nothing about real integrations.
- **Huge end-to-end suites.** Slow, flaky, and they fail far from the bug.
- **Ignoring flaky tests.** People learn to click "re-run", and real failures slip through.
- **No tests for authorisation.** The most common serious vulnerability class goes unchecked.

## Summary

- Unit tests for business rules, integration tests with real dependencies for most backend code, few end-to-end tests.
- Use Testcontainers to run the real database, queue and cache in tests.
- Contract tests or schema checks catch breaking changes between services.
- Test migrations, concurrency, failure paths and authorisation explicitly.
- Keep the suite fast and non-flaky, or people stop trusting it.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Vladimir Khorikov, *Unit Testing Principles, Practices, and Patterns* (Manning, 2020). The best book on what to test and what to mock.
- Ham Vocke, [The Practical Test Pyramid](https://martinfowler.com/articles/practical-test-pyramid.html) (martinfowler.com, 2018).
- Titus Winters, Tom Manshreck and Hyrum Wright (eds.), [*Software Engineering at Google*](https://abseil.io/resources/swe-book) (O'Reilly, 2020), free online; chapters 11 to 14 on testing at scale, including flaky tests.

### Watch

- Dave Farley, [Continuous Delivery YouTube channel](https://www.youtube.com/@ContinuousDelivery): many short episodes on test strategy, acceptance tests and contract testing, by a co-author of *Continuous Delivery*.

### Reference

- [Testcontainers](https://testcontainers.com/) documentation.
- [Pact documentation](https://docs.pact.io/): consumer-driven contract testing.
- [WireMock](https://wiremock.org/) for HTTP stubs of third-party services.

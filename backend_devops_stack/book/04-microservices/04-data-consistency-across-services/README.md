# 4.4 Data consistency across services: outbox, sagas, CDC

> Track: **Core** · Time: ~40 min · Prerequisites: [4.2 Communication between services](../02-communication-between-services/README.md), [2.7 Queues, background jobs and event logs](../../02-building-services/07-queues-and-background-jobs/README.md)
>
> You will be able to: explain why dual writes lose data, publish events reliably with the transactional outbox, implement a multi-service business transaction as a saga with compensations, and use change data capture to feed other systems.

## Why this matters

Once each service owns its database, "save the order and tell inventory" is no longer one transaction. The naive code (write to the database, then publish to Kafka) loses the event whenever the process crashes between the two, or publishes an event for an order that was rolled back. These bugs are rare, silent and expensive: stock that is never released, payments without orders. The patterns here make cross-service consistency correct by construction.

## The essentials

### The dual-write problem

```python
db.commit(order)          # 1
broker.publish(event)     # 2  -- crash here and the event is lost forever
```

Reversing the order is no better: the event can go out for an order whose commit then fails. There is no way to make two independent systems commit atomically without a distributed transaction protocol, and two-phase commit (2PC) across services is slow, blocks on coordinator failure, and is unsupported by most brokers and cloud services. The practical answer is to write to **one** system atomically and derive the rest from it.

### Transactional outbox

Write the event into an `outbox` table **in the same database transaction** as the state change. A separate relay reads the outbox and publishes to the broker, marking rows as sent.

```mermaid
sequenceDiagram
  participant S as Orders service
  participant DB as Orders DB
  participant R as Outbox relay
  participant B as Broker
  S->>DB: BEGIN; insert order; insert outbox row; COMMIT
  R->>DB: read unsent outbox rows (in order)
  R->>B: publish
  R->>DB: mark sent
```

The relay can crash after publishing and before marking: the event is published again. So delivery is at-least-once, and consumers must be idempotent (chapter 2.7). The relay is either a polling job (`SELECT ... FOR UPDATE SKIP LOCKED`) or change data capture on the outbox table.

The mirror pattern on the consumer side is the **inbox**: record processed message IDs in the same transaction as the consumer's state change.

### Change data capture (CDC)

CDC reads the database's own replication log (PostgreSQL's write-ahead log via logical decoding, MySQL's binlog) and turns committed changes into a stream of events. Debezium is the best-known open-source tool, usually publishing to Kafka. Uses: driving the outbox relay with no polling, feeding search indexes, caches and analytics from the source of truth (chapter 2.5), and migrating data between systems. Prefer publishing explicit outbox events to other teams over raw table changes, which leak your schema.

### Sagas

A **saga** (Garcia-Molina and Salem, 1987) is a business transaction made of a sequence of local transactions, each in one service. If a step fails, the saga runs **compensating transactions** for the steps already completed, in reverse order.

| Step | Action | Compensation |
| --- | --- | --- |
| 1 | Create order (pending) | Cancel order |
| 2 | Reserve stock | Release stock |
| 3 | Authorise payment | Void authorisation |
| 4 | Confirm order | (none: the saga can only go forward from here) |

Key properties:

- **Atomic in outcome, not isolated.** Other requests can see the intermediate state (a pending order, reserved stock). Design for it: use explicit states such as `PENDING`, and semantic locks.
- **Compensations are business actions**, not rollbacks: "refund" rather than "delete the payment". They must be idempotent and must eventually succeed (retry them).
- **Order steps so that the ones that cannot be undone come last** (sending an email, shipping a parcel), after the point of no return.

Coordinate sagas by orchestration (a workflow owns the steps; recommended for anything non-trivial) or choreography (each service reacts to the previous step's event), as in chapter 4.2.

### Reading across services

Without joins across databases, build **read models**: a service subscribes to the events it needs and keeps a local, denormalised copy for queries (the query side of CQRS). Accept that it lags slightly. For user-facing reads right after a write, return data from the write response or read from the owning service.

### Reconciliation

Even with all of this, run periodic reconciliation jobs that compare systems (orders versus payments, stock versus reservations) and alert on differences. They catch bugs no pattern prevents.

## In practice

```sql
-- One transaction: state change and event together
BEGIN;
INSERT INTO orders (id, customer_id, status, total_cents)
VALUES ('o-91', 812, 'PENDING', 4200);
INSERT INTO outbox (id, aggregate_id, type, payload)
VALUES (gen_random_uuid(), 'o-91', 'OrderPlaced.v1',
        '{"order_id":"o-91","customer_id":812,"total_cents":4200}');
COMMIT;
```

## Production checklist

- [ ] No code path writes to the database and a broker (or another service) as two independent steps.
- [ ] Events are published through an outbox (polling or CDC); consumers are idempotent (inbox or natural idempotency).
- [ ] Every multi-service business transaction is a saga with defined, idempotent, retried compensations.
- [ ] Irreversible steps come after the saga's point of no return.
- [ ] Intermediate states are explicit and visible to users and support.
- [ ] Reconciliation jobs compare related systems and alert on drift.
- [ ] Outbox lag (age of oldest unsent row) is monitored.

## Common mistakes

- **Publish after commit "and hope".** Crashes and deploys lose events.
- **Two-phase commit across services.** Blocking, fragile, and often unsupported.
- **Compensations that can fail permanently.** The saga gets stuck half-done; make them retryable and alert when they are not completing.
- **Forgetting the lack of isolation.** A user sees a pending order and acts on it; design states for it.
- **Exposing raw CDC table changes as the public contract.** Every schema change breaks consumers.

## Summary

- Dual writes to a database and a broker lose or invent events; write once and derive.
- The transactional outbox stores events in the same transaction as the state; a relay publishes them at least once.
- CDC turns the database log into an event stream for outbox relays and derived stores.
- Sagas replace distributed transactions with local steps plus compensations; they are not isolated.
- Build read models from events, and reconcile systems periodically.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Chris Richardson, *Microservices Patterns* (Manning, 2018). Sagas, outbox and CQRS in depth, with code.
- Chris Richardson, [Pattern: Transactional outbox](https://microservices.io/patterns/data/transactional-outbox.html) and [Pattern: Saga](https://microservices.io/patterns/data/saga.html).
- Hector Garcia-Molina and Kenneth Salem, "Sagas", SIGMOD 1987, [doi:10.1145/38713.38742](https://doi.org/10.1145/38713.38742).
- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd ed. (O'Reilly, 2026), chapters on stream processing and on derived data.
- Gunnar Morling, [Reliable Microservices Data Exchange With the Outbox Pattern](https://debezium.io/blog/2019/02/19/reliable-microservices-data-exchange-with-the-outbox-pattern/) (Debezium blog, 2019).

### Watch

- Caitie McCaffrey, "Applying the Saga Pattern" (GOTO 2015), on the [GOTO Conferences YouTube channel](https://www.youtube.com/@GOTO-). The talk that brought sagas back into mainstream microservice design.

### Reference

- [Debezium documentation](https://debezium.io/documentation/), including the outbox event router.
- PostgreSQL, [Logical Decoding](https://www.postgresql.org/docs/current/logicaldecoding.html).

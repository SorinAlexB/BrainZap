# 4.6 Transactions, isolation and consistency

> Track: **Core** · Time: ~20 min · Prerequisites: [4.1 Data modelling and SQL](../01-data-modelling-and-sql/README.md)
>
> You will be able to: say what ACID does and does not promise, name the anomalies each isolation level allows, prevent lost updates and double booking with the right locking or constraint, and read "consistency" claims of distributed databases critically.

## Why this matters

"We use transactions, so we are safe" is one of the most expensive beliefs in backend engineering. Under the default isolation level of PostgreSQL and MySQL, two concurrent requests can still both book the last seat, both apply the same coupon, or overwrite each other's edits. These bugs never show up in tests with one user and always show up on launch day.

## The essentials

### ACID in plain words

- **Atomicity**: all of the transaction's writes happen, or none do.
- **Consistency**: your constraints hold before and after (you define them; the database enforces them).
- **Isolation**: concurrent transactions do not see each other's partial work, to the degree the isolation level promises.
- **Durability**: once committed, the data survives a crash.

Isolation is the part with fine print.

### Isolation levels and anomalies

| Anomaly | What happens | Read committed | Repeatable read / snapshot | Serializable |
| --- | --- | --- | --- | --- |
| Dirty read | See another transaction's uncommitted write | Prevented | Prevented | Prevented |
| Non-repeatable read | The same row reads differently within one transaction | Possible | Prevented | Prevented |
| Lost update | Two read-modify-write cycles; one overwrites the other | Possible | Prevented in PostgreSQL (error on conflict); possible in MySQL | Prevented |
| Write skew | Two transactions read the same condition, each writes a different row, together they break a rule | Possible | Possible | Prevented |

PostgreSQL defaults to read committed, MySQL InnoDB to repeatable read. "Repeatable read" means different things in different databases, so test, do not assume.

### The double-booking race

```mermaid
sequenceDiagram
  participant A as Request A
  participant DB as Database
  participant B as Request B
  A->>DB: SELECT count(*) FROM bookings WHERE seat=12 -> 0
  B->>DB: SELECT count(*) FROM bookings WHERE seat=12 -> 0
  A->>DB: INSERT booking seat 12, COMMIT
  B->>DB: INSERT booking seat 12, COMMIT
  Note over A,B: Both succeed under read committed: seat 12 is double-booked
  Note over DB: Fix: UNIQUE (event_id, seat), or SELECT ... FOR UPDATE, or SERIALIZABLE with retry
```

*Check-then-act in two statements is a race at every isolation level below serializable; a constraint or a lock turns it into one atomic decision.*

### Tools for correctness, cheapest first

1. **A constraint** (`UNIQUE`, `CHECK`, exclusion constraints for overlapping ranges). The database decides atomically. Catch the violation and return a 409.
2. **Atomic updates**: `UPDATE stock SET qty = qty - 1 WHERE sku = $1 AND qty > 0` and check the row count. No read-modify-write in application code.
3. **Pessimistic locking**: `SELECT ... FOR UPDATE` locks the rows you read until commit. Use for short critical sections; lock rows in a consistent order to avoid deadlocks.
4. **Optimistic locking**: a `version` column; `UPDATE ... SET version = version + 1 WHERE id = $1 AND version = $2`. Zero rows updated means someone else changed it: reload and retry, or tell the user.
5. **Serializable isolation**: the database detects any anomaly and aborts one transaction with a serialization error. Correct by construction, but you must retry aborted transactions, and throughput drops under contention.

### Consistency beyond one database

The word "consistency" is overloaded: the C in ACID is about constraints; in distributed systems it means how replicas agree. **Linearizability** (strong consistency) means every read sees the latest committed write, as if there were one copy. **Eventual consistency** means replicas converge if writes stop. Between them sit read-your-writes, monotonic reads and causal consistency. The CAP theorem says that during a network partition a replicated system must choose between consistency and availability; PACELC adds that even without partitions you trade latency against consistency. Ask any database which guarantees it gives, under which failure, and check independent tests such as Jepsen's ([7.9](../../07-architecture/09-distributed-systems-failures/README.md)).

## In practice

Serializable transactions need a retry loop. In Python with psycopg:

```python
import psycopg
from psycopg import errors

def transfer(conn, src, dst, cents, attempts=5):
    for attempt in range(attempts):
        try:
            with conn.transaction():
                conn.execute("SET TRANSACTION ISOLATION LEVEL SERIALIZABLE")
                bal = conn.execute("SELECT balance FROM account WHERE id=%s", (src,)).fetchone()[0]
                if bal < cents:
                    raise ValueError("insufficient funds")
                conn.execute("UPDATE account SET balance = balance - %s WHERE id=%s", (cents, src))
                conn.execute("UPDATE account SET balance = balance + %s WHERE id=%s", (cents, dst))
            return
        except (errors.SerializationFailure, errors.DeadlockDetected):
            if attempt == attempts - 1:
                raise
```

## Production checklist

- [ ] Each invariant that concurrency could break is enforced by a constraint, an atomic update, a lock or serializable isolation.
- [ ] No read-modify-write of counters or balances in application code.
- [ ] Concurrent edits of the same record use optimistic locking and a clear 409 response.
- [ ] Code running at serializable (or catching deadlocks) retries with a limit.
- [ ] Transactions are short and lock rows in a consistent order.
- [ ] Tests run critical operations concurrently, not just sequentially.

## Common mistakes

- **Trusting the default isolation level** to prevent lost updates or double booking.
- **Check-then-insert in code** instead of a unique constraint.
- **Serializable without retries.** Users see random errors under load.
- **Long transactions** that hold locks while doing slow work, causing lock queues and timeouts.
- **"Strongly consistent" in a vendor brochure** accepted without asking which guarantee and under which failures.

## Summary

- ACID's isolation has levels; the defaults allow lost updates and write skew.
- Prefer constraints and atomic updates; then locks (pessimistic or optimistic); then serializable with retries.
- Test concurrency explicitly.
- Distributed "consistency" ranges from linearizable to eventual; ask what is guaranteed under failure.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd ed. (O'Reilly, 2026), the chapter on transactions. The clearest treatment of isolation anomalies.
- Hal Berenson et al., "A Critique of ANSI SQL Isolation Levels" (SIGMOD 1995), [Microsoft Research](https://www.microsoft.com/en-us/research/publication/a-critique-of-ansi-sql-isolation-levels/).
- BrainZap ML/AI stack, [15.7 Transactions](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/07-transactions), with runnable anomaly demos.

### Watch

- Martin Kleppmann, "Transactions: myths, surprises and opportunities" (Strange Loop 2015).

### Reference

- PostgreSQL, [Transaction isolation](https://www.postgresql.org/docs/current/transaction-iso.html) and [Explicit locking](https://www.postgresql.org/docs/current/explicit-locking.html).
- [Jepsen analyses](https://jepsen.io/analyses) of database consistency claims, and Jepsen's [consistency models map](https://jepsen.io/consistency).

# 4.2 PostgreSQL in production

> Track: **Core** · Time: ~20 min · Prerequisites: [3.2 HTTP API design](../../03-backend-services/02-http-api-design/README.md)
>
> You will be able to: design indexes from queries, read a query plan, choose an isolation level and avoid lost updates, size connection pools, and change a schema without downtime.

## Why this matters

The database is where most backend performance problems and almost all data-loss incidents live. A missing index turns a 2 ms query into a 4 s table scan once the table grows. A migration that rewrites a large table locks it for minutes and takes the API down. Two concurrent requests that read a balance, add to it and write it back lose money. PostgreSQL and MySQL are excellent defaults; using them well is a core backend skill.

## The essentials

### Start relational

For most services, a relational database (PostgreSQL is the most common choice for new projects) is the right first choice: transactions, constraints, joins, a mature query planner, and decades of operational knowledge. Choose something else when you have a specific reason (chapter 4.4).

### Let the database enforce invariants

Use `NOT NULL`, `UNIQUE`, `CHECK` and foreign keys. A unique constraint is the only reliable way to prevent duplicates under concurrency; application-level "check then insert" races.

### Indexes

An index (usually a B-tree) lets the database find rows without scanning the table, at the cost of slower writes and more storage.

- Index the columns in your `WHERE`, `JOIN` and `ORDER BY` clauses, driven by real queries.
- A **composite index** on `(customer_id, created_at)` serves `WHERE customer_id = ? ORDER BY created_at DESC`. Column order matters: equality columns first, then range or sort columns.
- Check with `EXPLAIN ANALYZE`: a `Seq Scan` on a large table for a selective query usually means a missing or unusable index.
- Functions on indexed columns (`WHERE lower(email) = ...`) cannot use a plain index; create an expression index or store normalised values.
- Unused indexes cost writes; remove them.

### Transactions and isolation

A transaction groups statements so they commit or roll back together (atomicity). Isolation levels decide what concurrent transactions see:

| Level (PostgreSQL) | Prevents | Still possible |
| --- | --- | --- |
| Read committed (default) | Dirty reads | Lost updates in read-modify-write, non-repeatable reads |
| Repeatable read | Non-repeatable reads, lost updates (one transaction aborts) | Write skew |
| Serializable | All anomalies: behaves like some serial order | Transactions may abort and must be retried |

The classic bug, a **lost update**: two requests both read `stock = 5`, both write `stock = 4`. Fixes, from simplest:

```sql
-- 1. Atomic update in one statement
UPDATE products SET stock = stock - 1 WHERE id = 42 AND stock > 0;
-- 2. Lock the row for the read-modify-write
SELECT stock FROM products WHERE id = 42 FOR UPDATE;
-- 3. Optimistic concurrency with a version column
UPDATE products SET stock = 4, version = version + 1 WHERE id = 42 AND version = 7;
```

Keep transactions short. Never hold one open across a network call to another service.

### Connection pools

Each PostgreSQL connection is a server process using memory; a few hundred is a practical ceiling on typical hardware. With 50 application instances × 20 connections each, you need 1,000: too many. Size pools with Little's law (chapter 1.6) and put a pooler such as PgBouncer in front when instance counts grow. Watch pool wait time.

### Zero-downtime migrations: expand and contract

Application instances running old and new code coexist during a deploy, so every schema change must work with both. Split breaking changes into steps:

```mermaid
flowchart LR
  A["Expand: add new column,<br/>nullable, no lock-heavy default"]:::data -->|"deploy 1"| B[Code writes both columns]:::service
  B -->|"background job"| C[Backfill old rows in small batches]:::service
  C -->|"deploy 2"| D[Code reads the new column]:::service
  D -->|"later release"| E["Contract: stop writing old,<br/>then drop it"]:::data
  B -.->|"rollback safe: old code still works"| A
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
```

*Expand and contract splits one risky schema change into steps that are each backward compatible, so any deploy can be rolled back.*

Dangerous operations on large tables: adding a column with a volatile default or a `NOT NULL` without default (older versions), changing a column type, creating an index without `CONCURRENTLY`, adding a foreign key or check constraint without `NOT VALID` then `VALIDATE`. Set a `lock_timeout` on migrations so they fail fast instead of queueing behind a long query and blocking all traffic.

### Replicas

Read replicas scale reads but lag behind the primary. A user who writes and immediately reads from a replica may not see their write; route such reads to the primary. Replication is not a backup: a `DELETE` replicates too (chapter 12.5).

## In practice

```sql
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, total_cents FROM orders
WHERE customer_id = 812 ORDER BY created_at DESC LIMIT 20;

CREATE INDEX CONCURRENTLY orders_customer_created_idx
  ON orders (customer_id, created_at DESC);

-- Slowest queries by total time (needs the pg_stat_statements extension)
SELECT query, calls, total_exec_time, mean_exec_time
FROM pg_stat_statements ORDER BY total_exec_time DESC LIMIT 10;
```

## Production checklist

- [ ] Invariants are enforced with constraints (unique, foreign key, not null, check).
- [ ] Every frequent query has a supporting index, verified with `EXPLAIN ANALYZE`.
- [ ] Slow-query logging or `pg_stat_statements` is on and reviewed.
- [ ] Read-modify-write paths use atomic updates, row locks or version checks.
- [ ] Connection pools are sized; total connections stay well under the server limit.
- [ ] Migrations are backward compatible, use `lock_timeout`, and build indexes concurrently.
- [ ] Read-your-writes paths read from the primary.

## Common mistakes

- **Check-then-insert for uniqueness.** Two requests both pass the check. Use a unique constraint and handle the violation.
- **Locking migrations.** `ALTER TABLE` on a hot table behind a long-running query blocks every request.
- **Too many connections.** Each instance opens a big pool; the database runs out of memory or connection slots.
- **Transactions spanning HTTP calls.** Locks are held for as long as the slowest dependency.
- **ORM-generated N+1 queries.** Look at the SQL your ORM actually runs.

## Summary

- Default to PostgreSQL; enforce invariants with constraints.
- Index from real queries; confirm with `EXPLAIN ANALYZE`; composite index column order matters.
- Read committed allows lost updates; use atomic updates, `FOR UPDATE` or version checks.
- Pool connections and keep the total small; add PgBouncer as you scale out.
- Change schemas with expand and contract so old and new code both work.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Markus Winand, [*Use The Index, Luke*](https://use-the-index-luke.com/), free online, and its book version *SQL Performance Explained* (2012). The clearest guide to indexing.
- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd ed. (O'Reilly, 2026), chapters on storage, replication and transactions.
- Egor Rogov, [*PostgreSQL 14 Internals*](https://postgrespro.com/community/books/internals) (Postgres Professional, 2023), free PDF. How MVCC, vacuum, locks and the planner work.
- Alex Petrov, *Database Internals* (O'Reilly, 2019). Storage engines and distributed databases from the inside.
- Stripe, [Online migrations at scale](https://stripe.com/blog/online-migrations) (2017): the expand-and-contract pattern on a real system.

### Watch

- CMU Database Group, [YouTube channel](https://www.youtube.com/@CMUDatabaseGroup): Andy Pavlo's full database systems courses (15-445/645) as recorded lectures.

### Reference

- PostgreSQL documentation: [Indexes](https://www.postgresql.org/docs/current/indexes.html), [Transaction Isolation](https://www.postgresql.org/docs/current/transaction-iso.html), [Using EXPLAIN](https://www.postgresql.org/docs/current/using-explain.html), [Explicit Locking](https://www.postgresql.org/docs/current/explicit-locking.html).
- [PgBouncer](https://www.pgbouncer.org/) documentation.

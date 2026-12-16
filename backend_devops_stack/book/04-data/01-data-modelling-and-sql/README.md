# 4.1 Data modelling and SQL

> Track: **Core** · Time: ~20 min · Prerequisites: [3.1 Anatomy of a production service](../../03-backend-services/01-anatomy-of-a-production-service/README.md)
>
> You will be able to: turn a domain into tables with keys and constraints, normalise to the right degree, write the joins, aggregates and window functions a service needs, and choose indexes from the queries you run.

## Why this matters

The schema outlives every line of application code. A missing unique constraint lets duplicate orders in; a `status` stored as free text grows twelve spellings of "cancelled"; a query without the right index is fine with 10,000 rows and takes the site down at 10 million. Good modelling and a little SQL fluency prevent problems that no amount of application code can fix later.

## The essentials

### From domain to tables

```mermaid
erDiagram
  CUSTOMER ||--o{ ORDERS : "places"
  ORDERS ||--|{ ORDER_LINE : "contains"
  PRODUCT ||--o{ ORDER_LINE : "appears in"
  CUSTOMER {
    uuid id PK
    text email UK "unique, lower-cased"
    timestamptz created_at
  }
  ORDERS {
    uuid id PK
    uuid customer_id FK
    text status "CHECK in (pending, paid, shipped, cancelled)"
    bigint total_cents "CHECK >= 0"
    timestamptz created_at
  }
  ORDER_LINE {
    uuid order_id PK, FK
    int line_no PK
    uuid product_id FK
    int quantity "CHECK > 0"
    bigint unit_price_cents "copied at order time"
  }
  PRODUCT {
    uuid id PK
    text sku UK
    bigint price_cents
  }
```

*Every relationship is a foreign key and every rule that must always hold is a constraint; the order line copies the price because history must not change when the catalogue does.*

Guidelines:

- **Every table has a primary key.** Surrogate keys (UUIDv7 or identity columns) are the default; keep natural keys (email, SKU) unique with a constraint.
- **Let the database enforce invariants**: `NOT NULL`, `UNIQUE`, `CHECK`, `FOREIGN KEY`. Application checks race; constraints do not.
- **Money is integer cents or `numeric`, never float. Time is `timestamptz` in UTC.**
- **Normalise to third normal form** (each fact stored once), then **denormalise deliberately** for read performance or history (copying the unit price into the order line is history, not duplication).
- **Use the right type**: enums or check constraints for statuses, `jsonb` only for truly schemaless attributes.

### The SQL you will write every week

```sql
-- Join and aggregate: revenue per customer this month
SELECT c.email, count(*) AS orders, sum(o.total_cents) / 100.0 AS revenue
FROM orders o
JOIN customer c ON c.id = o.customer_id
WHERE o.status = 'paid' AND o.created_at >= date_trunc('month', now())
GROUP BY c.email
HAVING count(*) > 1
ORDER BY revenue DESC
LIMIT 20;

-- Window function: each customer's latest order, without a self-join
SELECT * FROM (
  SELECT o.*, row_number() OVER (PARTITION BY customer_id ORDER BY created_at DESC) AS rn
  FROM orders o
) t WHERE rn = 1;

-- Upsert: idempotent insert keyed by the client's request id
INSERT INTO orders (id, customer_id, status, total_cents, request_id)
VALUES ($1, $2, 'pending', $3, $4)
ON CONFLICT (request_id) DO NOTHING
RETURNING id;
```

Also know: `LEFT JOIN` for optional relations (and its `IS NULL` anti-join), CTEs (`WITH ...`) for readable multi-step queries, and `EXPLAIN ANALYZE` to see what the database actually did.

### Indexes from queries

An index is a sorted structure (a B-tree by default) that turns a scan of every row into a lookup. Choose indexes from your real queries:

- Index columns used in `WHERE`, `JOIN` and `ORDER BY` of frequent queries.
- In a **composite index**, put equality columns first, then the range or sort column: `(customer_id, created_at DESC)` serves "this customer's orders, newest first".
- **Partial indexes** for hot subsets: `CREATE INDEX ... ON orders (created_at) WHERE status = 'pending'`.
- Every index slows writes and uses memory; drop the ones `pg_stat_user_indexes` shows are never used.
- Use **keyset pagination** (`WHERE created_at < $last ORDER BY created_at DESC LIMIT 50`) instead of large `OFFSET`s, which read and discard rows.

## In practice

Read a plan before and after adding an index:

```sql
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, total_cents FROM orders
WHERE customer_id = '0193...' ORDER BY created_at DESC LIMIT 20;
-- Before: Seq Scan on orders ... rows removed by filter: 4,999,980; time 410 ms
CREATE INDEX CONCURRENTLY orders_customer_created ON orders (customer_id, created_at DESC);
-- After:  Index Scan using orders_customer_created ... time 0.08 ms
```

`CONCURRENTLY` builds the index without blocking writes; use it on live tables ([4.2](../02-postgres-in-production/README.md)).

## Production checklist

- [ ] Every table has a primary key; natural keys have unique constraints.
- [ ] Invariants are constraints (NOT NULL, CHECK, UNIQUE, FOREIGN KEY), not only application code.
- [ ] Money is never a float; timestamps are `timestamptz`.
- [ ] Each frequent query has a supporting index, checked with `EXPLAIN ANALYZE` on production-sized data.
- [ ] Lists use keyset pagination.
- [ ] Unused indexes are reviewed and dropped.

## Common mistakes

- **No unique constraint on the natural key.** Duplicate customers or double orders under concurrency.
- **`SELECT *` in application code.** Fetches columns you do not need and breaks when columns are added.
- **Indexing every column separately.** The planner needs the composite index your query actually uses.
- **Testing queries on tiny data.** Plans change with size; test with realistic volumes.
- **Entity-attribute-value tables** for flexibility. Every query becomes a self-join; use columns or `jsonb`.

## Summary

- Model with keys, foreign keys and constraints; let the database guard invariants.
- Normalise first, denormalise on purpose (history and read speed).
- Joins, aggregates, window functions, upserts and CTEs cover most service queries.
- Indexes come from queries: equality columns first, then range or sort.
- Check plans with `EXPLAIN ANALYZE` and paginate with keysets.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Markus Winand, [*Use The Index, Luke*](https://use-the-index-luke.com/), free online. The best short guide to indexing for developers.
- Anthony Molinaro and Robert de Graaf, *SQL Cookbook*, 2nd edition (O'Reilly, 2020).
- Bill Karwin, *SQL Antipatterns, Volume 1* (Pragmatic Bookshelf, 2022).

### Watch

- CMU 15-445/645 Intro to Database Systems (Andy Pavlo), [course page with lecture videos](https://15445.courses.cs.cmu.edu/).

### Reference

- PostgreSQL, [SQL language documentation](https://www.postgresql.org/docs/current/sql.html) and [Using EXPLAIN](https://www.postgresql.org/docs/current/using-explain.html).

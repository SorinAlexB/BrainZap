# 4.3 ORMs and data-access patterns

> Track: **Core** · Time: ~15 min · Prerequisites: [4.1 Data modelling and SQL](../01-data-modelling-and-sql/README.md)
>
> You will be able to: choose between an ORM, a query builder and plain SQL, avoid N+1 queries and accidental lazy loading, keep transactions and connections short, and structure data access with repositories and a unit of work.

## Why this matters

ORMs (SQLAlchemy, Hibernate/JPA, Entity Framework, Prisma, GORM, ActiveRecord) make the first hundred queries easy and hide what each one costs. The classic production incident is a list page that ran one query for the list and one more per row, fine with 10 rows in development, 2,001 queries in production. Using an ORM well means always knowing what SQL it sends.

## The essentials

### Three ways to talk to a database

| Approach | Examples | Good for | Watch out for |
| --- | --- | --- | --- |
| Full ORM | Hibernate/JPA, SQLAlchemy ORM, Entity Framework, Prisma, ActiveRecord | CRUD-heavy domains, rich object graphs, migrations included | Hidden queries, lazy loading, complex SQL fights the abstraction |
| Query builder | jOOQ, SQLAlchemy Core, Knex, Kysely, Drizzle | Type-safe SQL with composition | Still need SQL knowledge |
| Plain SQL + mapping | sqlc, JDBI, Dapper, database/sql, psycopg | Reporting queries, hot paths, full control | Boilerplate without a generator |

Most teams mix them: the ORM for ordinary CRUD, hand-written SQL for reports and hot paths. sqlc-style generators (SQL in, typed functions out) give plain SQL with type safety.

### The N+1 problem

```mermaid
sequenceDiagram
  participant App as Handler
  participant ORM
  participant DB as PostgreSQL
  App->>ORM: list 50 orders
  ORM->>DB: SELECT * FROM orders LIMIT 50
  loop for each order (lazy loading)
    App->>ORM: order.customer.email
    ORM->>DB: SELECT * FROM customer WHERE id = ?
  end
  Note over App,DB: 51 queries, 51 round trips
  App->>ORM: list 50 orders, eager-load customer
  ORM->>DB: SELECT orders JOIN customer ... LIMIT 50
  Note over App,DB: 1 query
```

*Lazy loading turns one list into one query per row; eager loading with a join (or a second batched query with IN) fetches the same data in one or two round trips.*

Fixes: eager loading (`joinedload`/`selectinload` in SQLAlchemy, `JOIN FETCH` or entity graphs in JPA, `Include` in Entity Framework, `include` in Prisma), batching (DataLoader in GraphQL servers), or a purpose-built query. Detect it automatically: log query counts per request in development and fail tests that exceed a budget.

### Patterns behind every ORM

- **Repository**: a collection-like interface for aggregates (`orders.get(id)`, `orders.add(order)`) that hides queries from the domain ([2.2](../../02-programming-craft/02-design-principles/README.md)).
- **Unit of work**: tracks changed objects and writes them in one transaction at commit. The ORM session is one.
- **Data mapper vs active record**: the mapper keeps domain objects ignorant of the database (Hibernate, SQLAlchemy); active record puts save methods on the object (Rails, Eloquent). Active record is faster to start, the mapper scales better with complex domains.

### Connections and transactions

- Use a **connection pool**, sized to what the database can take across all instances (PostgreSQL connections are expensive; see PgBouncer in [4.2](../02-postgres-in-production/README.md)).
- **One transaction per request or command**, as short as possible. Never hold a transaction open while calling an external API or waiting on a user.
- Close sessions reliably (context managers, `try/finally`, framework scopes) or the pool runs dry.
- Use **optimistic locking** (a version column checked on update) for edits that may collide ([4.6](../06-transactions-and-consistency/README.md)).

### Migrations

Schema changes live in versioned migration files (Alembic, Flyway, Liquibase, EF migrations, Prisma Migrate), reviewed like code and run by the pipeline, never by hand. Make them backwards compatible so old and new code can run during a deploy: add a column, deploy code that writes it, backfill, then make it required (expand and contract).

## In practice

SQLAlchemy 2.0 with eager loading and a query budget test:

```python
from sqlalchemy import select, event
from sqlalchemy.orm import selectinload

def list_orders(session, limit=50):
    stmt = (select(Order)
            .options(selectinload(Order.customer), selectinload(Order.lines))
            .order_by(Order.created_at.desc())
            .limit(limit))
    return session.scalars(stmt).all()          # 3 queries, whatever the limit

def test_list_orders_query_budget(session, engine):
    count = 0
    def on_exec(*_): nonlocal count; count += 1
    event.listen(engine, "before_cursor_execute", on_exec)
    for o in list_orders(session):
        _ = o.customer.email, [l.quantity for l in o.lines]
    assert count <= 3
```

## Production checklist

- [ ] SQL logging or query counts per request are visible in development and staging.
- [ ] List endpoints eager-load or batch related data; tests enforce a query budget.
- [ ] Transactions are short and never span network calls to other services.
- [ ] The pool size times instance count fits the database's connection limit.
- [ ] Migrations are versioned, reviewed, backwards compatible and run by the pipeline.
- [ ] Hot paths and reports use hand-written, reviewed SQL.

## Common mistakes

- **Lazy loading in loops and templates.** The N+1 problem, invisible until production data.
- **Loading whole entities to read one column.** Select only what you need for lists and exports.
- **Session per application instead of per request.** Stale data and memory growth.
- **Holding a transaction during an HTTP call.** Locks held for seconds, pool exhausted.
- **Editing the schema by hand in production.** The next migration fails and environments drift.

## Summary

- ORM for CRUD, query builders or plain SQL for complex and hot queries; know the SQL either way.
- Kill N+1 with eager loading or batching, and enforce query budgets in tests.
- Repositories and the unit of work keep data access out of domain logic.
- Short transactions, a correctly sized pool, and versioned, backwards-compatible migrations.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Fowler, *Patterns of Enterprise Application Architecture* (Addison-Wesley, 2002): repository, unit of work, data mapper, active record.
- Vlad Mihalcea, *High-Performance Java Persistence* (self-published, 2016). Deep on Hibernate, batching and locking; useful beyond Java.
- Harry Percival and Bob Gregory, [*Architecture Patterns with Python*](https://www.cosmicpython.com/) (O'Reilly, 2020), free online: repository and unit of work in practice.

### Watch

- Mike Bayer, "Introduction to SQLAlchemy" (PyCon 2013 tutorial), by SQLAlchemy's author.

### Reference

- SQLAlchemy, [relationship loading techniques](https://docs.sqlalchemy.org/en/20/orm/queryguide/relationships.html).
- [sqlc documentation](https://docs.sqlc.dev/); [Flyway](https://documentation.red-gate.com/flyway) and [Alembic](https://alembic.sqlalchemy.org/) migration tools.

# 13.1 Multi-tenancy and tenant isolation

> Track: **Core** · Time: ~20 min · Prerequisites: [4.2 PostgreSQL in production](../../04-data/02-postgres-in-production/README.md), [6.2 Authentication and authorization](../../06-security/02-authentication-and-authorization/README.md)
>
> You will be able to: choose a tenancy model (pooled, bridge or silo) per resource, carry tenant context safely through every request, job and log, enforce isolation in the database with row-level security, contain noisy neighbours, and onboard, move and offboard tenants.

## Why this matters

A SaaS product serves many customers (tenants) from shared software. Sharing is what makes it cheap to run and fast to improve; it is also how one customer's data ends up on another customer's screen, the single most damaging bug a SaaS can ship. Tenancy decisions touch the data model, security, cost, performance and sales (enterprise customers will ask how their data is isolated), so they belong at the start of the design.

## The essentials

### Three models, chosen per resource

| Model | What is shared | Isolation | Cost per tenant | Typical use |
| --- | --- | --- | --- | --- |
| **Pool** | Everything: one database, rows tagged with `tenant_id` | Logical (code and RLS) | Lowest | Self-serve and SMB plans |
| **Bridge** | Shared app, separate schema or database per tenant | Stronger | Medium | Mid-market, per-tenant restores |
| **Silo** | A full stack (or cell) per tenant | Strongest, physical | Highest | Enterprise, regulated, data residency |

Most products mix them: pooled by default, siloed databases for the largest or regulated customers, and some resources (search index, object storage prefix, encryption key) per tenant even in the pool. Design so a tenant can be moved from pool to silo later.

### Tenant context: decided once, carried everywhere

```mermaid
flowchart LR
  Req["Request<br/>acme.app.com + session"]:::client -->|"resolve tenant from<br/>verified token, not from a header"| MW[Auth middleware]:::service
  MW -->|"tenant_id in request context"| H[Handler]:::service
  H -->|"BEGIN; SET LOCAL app.tenant_id"| DB[("PostgreSQL<br/>RLS policies on every table")]:::data
  H -->|"job payload includes tenant_id"| Q[[Queue]]:::infra
  Q -->|"worker sets context first"| Wk[Worker]:::service
  Wk -->|"SET LOCAL app.tenant_id"| DB
  H -->|"key prefix t:acme:"| Cache[(Cache)]:::data
  H -->|"tenant_id on every log, metric, trace"| Obs[Observability]:::note
  H -.->|"missing tenant context"| Fail["Fail closed: error,<br/>never 'all tenants'"]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The tenant is derived from a verified identity at the edge and travels with every query, job, cache key and log line; without it, code fails instead of seeing everything.*

Rules: derive the tenant from the authenticated session or token (a user may belong to several tenants, so the session holds the active one, checked against memberships ([13.2](../02-accounts-organisations-and-roles/README.md))); never trust a tenant id sent by the client without that check; put tenant id in every queue message, cache key, object storage path, search document and log line.

### Enforce isolation in the database

In the pool model, a forgotten `WHERE tenant_id = ?` is a data leak. Make the database refuse it with **PostgreSQL row-level security (RLS)**: every tenant table has a policy comparing `tenant_id` to a per-transaction setting, and the application connects as a role that cannot bypass RLS. Composite primary keys or indexes starting with `tenant_id` also help performance.

Beware of connection pools: set the tenant with `SET LOCAL` inside a transaction so it cannot leak to the next request that reuses the connection.

### Noisy neighbours and fairness

One tenant's bulk import must not slow everyone else. Use per-tenant rate limits and quotas ([6.9](../../06-security/09-rate-limiting-and-abuse/README.md)), fair queuing (per-tenant queues or weighted scheduling for jobs), per-tenant statement timeouts, and per-tenant metrics so you can see who is consuming what. Very large tenants graduate to their own partition, database or cell.

### Cells

A **cell** is a complete copy of the stack serving a subset of tenants, with a thin routing layer in front. Cells cap the blast radius of a bad deploy or overload to a fraction of customers, and make silo tenants just "a cell with one tenant". They add deploy and routing work, so they suit products past early scale.

### Lifecycle: onboard, migrate, offboard

- **Onboarding** creates the tenant record, default roles, keys and any per-tenant resources automatically and idempotently.
- **Schema migrations** must run across all tenants: one migration for the pool, a controlled fan-out for schema- or database-per-tenant ([4.8](../../04-data/08-schema-evolution-and-cdc/README.md)).
- **Moving a tenant** (to a silo or another region) needs export, copy, verification and a short write freeze, so build tenant-scoped export early.
- **Offboarding** deletes or exports data within the contract's timeline, including backups, search, caches and logs, and records that it happened.

## In practice

Row-level security on a pooled table, with the tenant set per transaction:

```sql
CREATE TABLE orders (
  tenant_id uuid NOT NULL,
  id        uuid NOT NULL DEFAULT gen_random_uuid(),
  total     numeric(12,2) NOT NULL,
  PRIMARY KEY (tenant_id, id)
);
ALTER TABLE orders ENABLE ROW LEVEL SECURITY;
ALTER TABLE orders FORCE ROW LEVEL SECURITY;          -- applies to the table owner too

CREATE POLICY tenant_isolation ON orders
  USING      (tenant_id = current_setting('app.tenant_id', true)::uuid)
  WITH CHECK (tenant_id = current_setting('app.tenant_id', true)::uuid);

-- the app connects as a role without BYPASSRLS
```

```python
def with_tenant(conn, tenant_id):
    with conn.transaction():
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (str(tenant_id),))  # true = local to txn
        yield conn
```

If `app.tenant_id` is not set, `current_setting(..., true)` returns null and the policy matches no rows: the query fails closed. Add a test that runs every endpoint as two tenants and asserts neither can see the other's data.

## Production checklist

- [ ] The tenancy model is chosen per resource and recorded in an ADR, with a path from pool to silo.
- [ ] Tenant context comes from verified identity and is carried in requests, jobs, caches, storage paths and logs.
- [ ] RLS (or schema or database separation) enforces isolation; the app role cannot bypass it.
- [ ] Cross-tenant tests run in CI for every endpoint.
- [ ] Per-tenant rate limits, quotas, timeouts and usage metrics exist.
- [ ] Onboarding, export, migration and offboarding are automated and tested.

## Common mistakes

- **Trusting a tenant id from a header or URL.** An attacker changes one character and reads another tenant.
- **Relying only on `WHERE` clauses.** One forgotten filter in a report query leaks data; RLS catches it.
- **Session-level tenant settings with pooled connections.** The next request inherits the previous tenant.
- **Shared cache keys.** `user:42` collides across tenants; prefix everything.
- **No plan for the whale.** One huge customer arrives and the pooled database cannot cope or meet their isolation demands.

## Summary

- Pool, bridge and silo trade cost for isolation; mix them per resource and per plan.
- Resolve the tenant once from verified identity and carry it everywhere; fail closed without it.
- Enforce isolation in the database with RLS and test across tenants.
- Contain noisy neighbours with per-tenant limits; use cells to limit blast radius at scale.
- Automate the tenant lifecycle from onboarding to offboarding.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Tod Golding, *Building Multi-Tenant SaaS Architectures* (O'Reilly, 2024).
- AWS, [SaaS Architecture Fundamentals](https://docs.aws.amazon.com/whitepapers/latest/saas-architecture-fundamentals/saas-architecture-fundamentals.html) whitepaper.
- Microsoft, [Architect multitenant solutions on Azure](https://learn.microsoft.com/en-us/azure/architecture/guide/multitenant/overview).

### Watch

- GOTO Book Club, [Building Multi-Tenant SaaS Architectures, with Tod Golding](https://www.buzzsprout.com/1714721/16489454).

### Reference

- PostgreSQL, [Row security policies](https://www.postgresql.org/docs/current/ddl-rowsecurity.html).
- AWS Well-Architected, [Reducing the scope of impact with cell-based architecture](https://docs.aws.amazon.com/wellarchitected/latest/reducing-scope-of-impact-with-cell-based-architecture/reducing-scope-of-impact-with-cell-based-architecture.html).

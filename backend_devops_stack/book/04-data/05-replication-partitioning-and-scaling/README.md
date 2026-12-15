# 4.5 Replication, partitioning and scaling databases

> Track: **Core** · Time: ~20 min · Prerequisites: [4.2 PostgreSQL in production](../02-postgres-in-production/README.md)
>
> You will be able to: scale a database in the right order (indexes, pooling, caching, replicas, partitioning, sharding), use read replicas without serving stale data to the wrong user, partition big tables, and know what sharding costs before you choose it.

## Why this matters

When the database is the bottleneck, teams often jump straight to "we need to shard". Sharding is the most expensive option: cross-shard queries, rebalancing and operational load for years. Most services get ten times more headroom from the cheaper steps first. When you do need replicas or shards, replication lag and hot partitions cause the subtle bugs: "I saved it and it disappeared", and one shard on fire while the others idle.

## The essentials

### Scale in this order

```mermaid
flowchart TD
  P[Database is the bottleneck]:::risk --> A[1. Fix queries and indexes]:::service
  A --> B[2. Connection pooling and a bigger instance]:::service
  B --> C[3. Cache hot reads]:::service
  C --> D[4. Read replicas for read-heavy load]:::data
  D --> E[5. Partition large tables inside one database]:::data
  E --> F[6. Split data by service or by function]:::data
  F --> G[7. Shard by key across databases]:::infra
  G -.->|"cost: cross-shard queries, rebalancing,<br/>distributed transactions"| X[Only when 1 to 6 are exhausted]:::note
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Each step down costs more to build and run; most services stop at step 4 or 5.*

A single modern PostgreSQL or MySQL instance with good indexes handles tens of thousands of simple queries per second and terabytes of data. Measure before you climb.

### Replication

**Leader-follower** (primary-replica) replication is the default: all writes go to the leader, which streams its log to followers; reads can go to followers.

- **Asynchronous** replication: fast writes, but followers lag (milliseconds, sometimes seconds), and the last writes can be lost on failover.
- **Synchronous** replication: a commit waits for at least one follower, so no data loss on failover, at the cost of write latency.

Read replicas create **read-your-writes** problems: a user saves a profile, the next page reads from a lagging replica and shows the old one. Fixes: read from the leader for a short time after a user writes (or for that user's own data), or wait until the replica has replayed the write's log position. Monitor replication lag and take lagging replicas out of rotation.

Replication is also for **availability**: a managed service (Amazon RDS or Aurora, Cloud SQL, Azure Database) or Patroni on your own servers promotes a follower when the leader fails. Practise failover; clients must reconnect.

### Partitioning inside one database

Declarative partitioning splits a big table into child tables by range (month), list (region) or hash, while queries still see one table. Benefits: old partitions are dropped instantly instead of slow `DELETE`s, indexes stay small, and queries that filter on the partition key skip irrelevant partitions. It is the right tool for time-series data like events, logs and orders by month.

### Sharding across databases

Sharding puts different rows on different database servers by a **shard key**.

| Choice | Effect |
| --- | --- |
| Shard key = tenant or customer id | Most queries stay on one shard; big tenants can become hot |
| Hash of the key | Even spread; range queries hit every shard |
| Range of the key | Range queries stay local; hot spots at the newest range |
| Directory (lookup table) | Flexible moves of tenants; the directory is a critical dependency |

Costs: queries across shards need scatter-gather, joins and transactions across shards are hard ([7.7](../../07-architecture/07-data-consistency-across-services/README.md)), and rebalancing data is an operation you must build and test. Distributed SQL databases (CockroachDB, YugabyteDB, Google Spanner, Citus for PostgreSQL) do much of this for you, with their own trade-offs in latency and cost.

## In practice

Monthly range partitioning in PostgreSQL, and dropping old data:

```sql
CREATE TABLE events (
  id bigint GENERATED ALWAYS AS IDENTITY,
  tenant_id uuid NOT NULL,
  created_at timestamptz NOT NULL,
  payload jsonb NOT NULL,
  PRIMARY KEY (id, created_at)            -- the partition key must be part of the primary key
) PARTITION BY RANGE (created_at);

CREATE TABLE events_2026_12 PARTITION OF events
  FOR VALUES FROM ('2026-12-01') TO ('2027-01-01');

-- Retention: instant, no vacuum storm
DROP TABLE events_2025_11;
```

Checking replica lag on a PostgreSQL leader:

```sql
SELECT client_addr, state, replay_lag FROM pg_stat_replication;
```

Create future partitions ahead of time with a scheduled job or the `pg_partman` extension, and alert if next month's partition is missing.

## Production checklist

- [ ] Before scaling out, slow queries, indexes and pooling have been addressed and measured.
- [ ] Replication lag is monitored and alerted on; lagging replicas leave the read pool.
- [ ] Read-your-writes paths read from the leader or wait for the replica.
- [ ] Failover is automatic and has been tested; clients reconnect.
- [ ] Large time-based tables are partitioned with automated partition creation and retention.
- [ ] A sharding decision, if made, is recorded with the key, the rebalancing plan and the cross-shard query strategy.

## Common mistakes

- **Sharding first.** Years of complexity for load one well-indexed database could serve.
- **Reading your own writes from a replica.** Users see their changes vanish and save again.
- **A shard key that concentrates load.** Sharding by date sends every write to the newest shard.
- **Deleting old rows from a huge table.** Hours of locks and bloat; drop a partition instead.
- **Untested failover.** The first real failover is also the first time anyone sees it.

## Summary

- Scale in order: queries, pooling, caching, replicas, partitioning, functional split, then sharding.
- Replicas add read capacity and availability; handle lag and read-your-writes.
- Partition big time-series tables; drop partitions for retention.
- Choose a shard key from your access patterns; plan rebalancing before you need it.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd edition (O'Reilly, 2026), chapters on replication and partitioning (sharding). The 1st edition (2017) covers the same ground.
- BrainZap ML/AI stack, [15.5 Replication](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/05-replication) and [15.6 Partitioning](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/06-partitioning), with runnable simulations.
- Notion engineering, [Herding elephants: lessons learned from sharding Postgres at Notion](https://www.notion.com/blog/sharding-postgres-at-notion) (2021).

### Watch

- Lukas Fittl, pganalyze's "5mins of Postgres" series on YouTube, including episodes on partitioning and replication.

### Reference

- PostgreSQL, [Table partitioning](https://www.postgresql.org/docs/current/ddl-partitioning.html) and [High availability and replication](https://www.postgresql.org/docs/current/high-availability.html).
- [Patroni documentation](https://patroni.readthedocs.io/).

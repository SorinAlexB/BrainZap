# 4.8 Schema evolution and change data capture

> Track: **Deep** · Time: ~20 min · Prerequisites: [4.2 PostgreSQL in production](../02-postgres-in-production/README.md), [7.7 Data consistency across services](../../07-architecture/07-data-consistency-across-services/README.md)
>
> You will be able to: evolve database schemas and message formats without downtime or broken consumers, choose compatibility rules for events, run change data capture (CDC) from PostgreSQL with Debezium or logical replication, and handle snapshots, ordering and deletes in derived systems.

## Why this matters

Data outlives code. Tables, events and API payloads are read by old and new versions of services at the same time during every deploy, and by consumers you may not even know about. A careless rename takes production down or silently corrupts an analytics pipeline. Change data capture turns your database into a stream that feeds caches, search, analytics and other services, which makes schema discipline even more important: every column change is now a contract change.

## The essentials

### The rule: old and new must coexist

During a rolling deploy, old and new code run against the same database and read the same messages. So every change is made in **backward- and forward-compatible steps** (expand and contract, [4.2](../02-postgres-in-production/README.md)):

| Change | Safe sequence |
| --- | --- |
| Add a column | Add nullable (or with a constant default), deploy code that writes it, backfill, then add constraints |
| Rename a column | Add new, write both, backfill, read new, stop writing old, drop old later |
| Change a type | New column of the new type, same as a rename |
| Drop a column | Stop reading, stop writing, deploy, then drop |
| Split a table | New table, dual write or CDC-fed copy, switch reads, retire old |

Tools help: migration frameworks (Flyway, Liquibase, Alembic, Prisma Migrate, Atlas), online schema change tools for MySQL (gh-ost, pt-online-schema-change), and pgroll or Reshape for PostgreSQL expand-and-contract with versioned views. Lint migrations in CI for locking operations (squawk for PostgreSQL).

### Evolving events and messages

Events are contracts with every consumer. Use a schema (Avro, Protobuf or JSON Schema), keep it in a registry, and check compatibility in CI:

- **Backward compatible**: new readers can read old data (add optional fields with defaults; do not remove required fields). Lets you upgrade consumers first.
- **Forward compatible**: old readers can read new data (they ignore unknown fields). Lets you upgrade producers first.
- **Full**: both. The safest default for shared topics.

Never reuse a removed field's name or number. For breaking changes, publish a new event type or a versioned topic (`orders.v2`) alongside the old one and migrate consumers.

### Change data capture

```mermaid
flowchart LR
  App[Services write normally]:::service -->|"INSERT, UPDATE, DELETE"| PG[(PostgreSQL)]:::data
  PG -->|"write-ahead log via<br/>logical replication slot"| DBZ["CDC connector<br/>(Debezium)"]:::infra
  DBZ -->|"1. initial snapshot,<br/>2. ordered changes per key"| K[[Kafka topics<br/>one per table or outbox]]:::infra
  SR[(Schema registry)]:::data -.->|"compatibility checks"| K
  K -->|"upserts and tombstones"| C1[Search indexer]:::service
  K -->|"append"| C2[Warehouse or lakehouse]:::data
  K -->|"invalidate"| C3[Cache]:::data
  PG -.->|"slot not consumed:<br/>WAL grows, disk fills"| Risk[Disk-full outage]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*CDC reads committed changes from the database log in order and publishes them, so derived systems follow the source without dual writes; an unconsumed replication slot makes the log grow until the disk fills.*

CDC reads the database's replication log (PostgreSQL write-ahead log via logical decoding, MySQL binlog), so it captures every committed change, in commit order, without touching application code. Debezium is the most widely used open-source connector set; cloud providers offer managed equivalents (AWS DMS, Google Datastream). Essentials:

- **Snapshot then stream.** A new connector first snapshots existing rows, then streams changes from a consistent position.
- **Ordering per key.** Partition topics by primary key so all changes to one row arrive in order.
- **Deletes** become tombstones (a key with a null value) that compacted topics and consumers must honour.
- **Table CDC versus outbox CDC.** Capturing tables exposes your internal schema to everyone. For events other teams consume, capture an **outbox** table with deliberate, versioned event payloads instead ([7.7](../../07-architecture/07-data-consistency-across-services/README.md)).
- **Replication slots** retain WAL until consumed. Monitor slot lag and set `max_slot_wal_keep_size` so a stuck connector cannot fill the primary's disk.
- **Schema changes flow through.** Adding a column appears in the change events; renames and drops break consumers unless you follow the rules above.

## In practice

A Debezium PostgreSQL connector capturing only the outbox, routed to per-aggregate topics (Kafka Connect config, abridged):

```json
{
  "name": "orders-outbox",
  "config": {
    "connector.class": "io.debezium.connector.postgresql.PostgresConnector",
    "plugin.name": "pgoutput",
    "database.hostname": "orders-db",
    "database.dbname": "orders",
    "database.user": "cdc_reader",
    "database.password": "${secrets:orders/cdc-password}",
    "topic.prefix": "orders",
    "table.include.list": "public.outbox",
    "slot.name": "orders_outbox",
    "publication.autocreate.mode": "filtered",
    "transforms": "outbox",
    "transforms.outbox.type": "io.debezium.transforms.outbox.EventRouter",
    "transforms.outbox.route.by.field": "aggregate_type",
    "transforms.outbox.table.field.event.key": "aggregate_id"
  }
}
```

On the database: `ALTER SYSTEM SET max_slot_wal_keep_size = '50GB';` and an alert when `pg_replication_slots` shows lag above a threshold.

## Production checklist

- [ ] Every migration is backward compatible with the running code; breaking changes use expand and contract.
- [ ] Migrations are linted in CI for locking operations and run with a lock timeout.
- [ ] Shared events have schemas in a registry with compatibility checks in CI.
- [ ] Cross-team events come from an outbox, not raw table CDC.
- [ ] Replication slot lag is monitored and capped; connectors have restart runbooks.
- [ ] Consumers handle tombstones, replays and out-of-order delivery across keys.

## Common mistakes

- **Rename in one step.** The old code still running during the deploy fails on every query.
- **Removing a field consumers still read.** Pipelines break hours later, far from the change.
- **Raw table CDC as a public API.** Internal refactors become breaking changes for other teams.
- **Forgotten replication slots.** A paused connector fills the primary's disk.
- **Ignoring deletes.** Search and caches keep showing data that no longer exists.

## Summary

- Change schemas in compatible steps so old and new code coexist.
- Treat events as contracts: schemas, a registry, compatibility checks and versioned breaking changes.
- CDC streams committed changes in order from the database log; prefer outbox CDC for shared events.
- Watch replication slots and handle snapshots, tombstones and replays.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd edition (O'Reilly, 2026). Chapters on encoding and evolution, and on derived data.
- Martin Kleppmann, [Turning the database inside out](https://martin.kleppmann.com/2015/03/04/turning-the-database-inside-out.html) and [Getting data out of databases: change data capture](https://martin.kleppmann.com/2015/11/13/change-data-capture-at-all-your-base.html).
- Scott Ambler and Pramod Sadalage, *Refactoring Databases: Evolutionary Database Design* (Addison-Wesley, 2006).

### Watch

- Martin Kleppmann, "Turning the database inside out with Apache Samza" ([Strange Loop 2014](https://thestrangeloop.com/2014/turning-the-database-inside-out-with-apache-samza.html)), on YouTube.

### Reference

- [Debezium documentation](https://debezium.io/documentation/), including the outbox event router.
- PostgreSQL, [Logical replication](https://www.postgresql.org/docs/current/logical-replication.html).
- [pgroll](https://github.com/xataio/pgroll), [squawk](https://squawkhq.com/), [gh-ost](https://github.com/github/gh-ost).

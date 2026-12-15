# Part 4: Data

Where the data lives and how it stays correct: modelling and SQL, running PostgreSQL in production, data access from code, choosing a datastore, scaling with replication and partitioning, and the transaction and consistency guarantees you are really getting. Deep chapters cover search, schema evolution and change data capture, and streams, batch and analytics storage.

Roadmaps this part serves: Backend, Software Architect.

## What you will be able to do

- Model data in tables and write the SQL a service needs, with the right indexes.
- {'Run PostgreSQL in production': 'connections, migrations, vacuum, backups and monitoring.'}
- Pick a datastore for a workload and explain the trade-off.
- Scale a database with replicas and partitions, and reason about isolation levels and anomalies.

## Chapters

| # | Chapter | Track | Time |
| --- | --- | --- | --- |
| 4.1 | [Data modelling and SQL](01-data-modelling-and-sql/README.md) | Core | ~20 min |
| 4.2 | [PostgreSQL in production](02-postgres-in-production/README.md) | Core | ~45 min |
| 4.3 | [ORMs and data-access patterns](03-orms-and-data-access-patterns/README.md) | Core | ~15 min |
| 4.4 | [Choosing a datastore: key-value, document, wide-column](04-choosing-a-datastore/README.md) | Core | ~35 min |
| 4.5 | [Replication, partitioning and scaling databases](05-replication-partitioning-and-scaling/README.md) | Core | ~20 min |
| 4.6 | [Transactions, isolation and consistency](06-transactions-and-consistency/README.md) | Core | ~20 min |
| 4.7 | [Full-text search](07-search/README.md) | Deep | ~20 min |
| 4.8 | [Schema evolution and change data capture](08-schema-evolution-and-cdc/README.md) | Deep | ~20 min |
| 4.9 | [Streams, batch and analytics storage](09-streams-batch-and-analytics/README.md) | Deep | ~20 min |

On the fast track, read the Core chapters and skip the Deep ones (4.7, 4.8, 4.9) until you need them; no Core chapter depends on a Deep one.

# 4.4 Choosing a datastore: key-value, document, wide-column

> Track: **Core** · Time: ~15 min · Prerequisites: [4.2 Relational databases in production](../02-postgres-in-production/README.md)
>
> You will be able to: match a workload to a datastore family, design a key-value or wide-column table from its access patterns, and decide when a second datastore is worth its operational cost.

## Why this matters

"We use MongoDB because it scales" and "we added Elasticsearch as our primary store" are decisions teams regret for years. Every datastore family makes different trade-offs between query flexibility, consistency, scaling and operations. Adding one also adds backups, monitoring, upgrades, security patches and on-call knowledge. The right question is not "which is best" but "which access patterns do we have, and what does the relational default fail to do for them".

## The essentials

### The families

```mermaid
flowchart TD
  S[New data to store]:::note --> Q1{"Business records with<br/>invariants and ad-hoc queries?"}
  Q1 -->|"yes"| PG[(Relational: PostgreSQL)]:::data
  Q1 -->|"no"| Q2{"Files or blobs?"}
  Q2 -->|"yes"| OBJ[(Object storage)]:::data
  Q2 -->|"no"| Q3{"Only lookups by key,<br/>huge scale or TTL?"}
  Q3 -->|"yes"| KV[(Key-value: Redis, DynamoDB)]:::data
  Q3 -->|"no"| Q4{"Full-text search<br/>or relevance?"}
  Q4 -->|"yes"| SR[(Search index fed from<br/>the source of truth)]:::data
  Q4 -->|"no"| Q5{"Extreme write rate,<br/>time series, multi-region writes?"}
  Q5 -->|"yes"| WC[(Wide-column or time series)]:::data
  Q5 -->|"no"| PG
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Start from the access patterns; most paths end at a relational database, with specialised stores added for the access patterns it serves badly.*

| Family | Examples | Model | Great for | Weak at |
| --- | --- | --- | --- | --- |
| Relational | PostgreSQL, MySQL | Tables, SQL, joins, transactions | Most business data; ad-hoc queries; invariants | Horizontal write scaling (needs sharding or a distributed SQL database) |
| Key-value | Redis, DynamoDB (also document) | Get and put by key | Sessions, caches, counters, simple lookups at huge scale | Queries other than by key |
| Document | MongoDB, Couchbase | JSON documents, secondary indexes | Self-contained aggregates read and written together | Cross-document joins and transactions (supported, but costly) |
| Wide-column | Cassandra, ScyllaDB, Bigtable | Partition key + clustering key, sorted rows | Very high write rates, time series, multi-region writes | Ad-hoc queries; anything not designed into the key |
| Search | Elasticsearch, OpenSearch | Inverted index, relevance scoring | Full-text search, faceting, log search | Being the system of record; transactions |
| Distributed SQL | CockroachDB, Spanner, YugabyteDB | SQL over automatically sharded, replicated storage | Relational model with horizontal scale and multi-region | Latency of distributed transactions; cost and complexity |
| Object storage | S3, GCS, Azure Blob | Immutable blobs by key | Files, backups, data lakes | Small frequent updates; low-latency queries |
| Time series | Prometheus, TimescaleDB, InfluxDB | Timestamped samples, downsampling | Metrics, sensor data | General business data |

### Design from access patterns

Relational schemas are designed from the data, then queried any way you like. Key-value and wide-column stores invert this: you list every query first, then design keys so each query is a single key lookup or a single partition range scan. Adding a new query later can mean a new table or index and a backfill.

Example, DynamoDB-style single-table design for "orders of a customer, newest first":

| Partition key | Sort key | Attributes |
| --- | --- | --- |
| `CUSTOMER#812` | `ORDER#2026-12-01T10:22:00Z#o-91` | total, status |
| `CUSTOMER#812` | `ORDER#2026-11-28T08:01:00Z#o-77` | total, status |

One query on partition `CUSTOMER#812`, sort key descending, limit 20.

### Partitions and hot keys

Horizontally scaled stores split data by partition key. All traffic for one key goes to one partition, so a celebrity user or a global counter becomes a **hot key**. Choose high-cardinality keys, and spread unavoidable hot keys (write sharding: `counter#0..9`, summed on read).

### Consistency choices

Many distributed stores let you choose per request: strong reads (from the leader or a quorum) or eventually consistent reads (cheaper, possibly stale). Know which one your code uses. The ML/AI stack's [replication chapter](https://github.com/SorinAlexB/BrainZap/blob/main/ml_ai_stack/book/15-system-design/05-replication/README.md) explains quorums and stale reads in depth.

### Polyglot persistence, carefully

It is normal to end up with PostgreSQL as the system of record plus Redis for caching and OpenSearch for search. Keep one store as the source of truth and feed the others from it, ideally from a change stream (chapter 7.7), rather than writing to several stores from application code (dual writes drift apart).

## Production checklist

- [ ] The access patterns (queries, rates, sizes, latency targets) are written down before choosing.
- [ ] There is one system of record for each piece of data.
- [ ] Derived stores (search, cache) are rebuilt from the source of truth, not dual-written.
- [ ] Partition keys have high cardinality; hot keys are identified and mitigated.
- [ ] Each datastore has backups, monitoring, upgrade plans and an owner.
- [ ] Read consistency level is chosen deliberately per query.

## Common mistakes

- **Choosing NoSQL for "scale" at 100 requests per second.** PostgreSQL on one machine handles far more than most products ever need.
- **Search engine as primary database.** It is optimised for search, not durability and transactions.
- **Designing a wide-column table like a relational one.** Queries that are not on the key become full scans.
- **Dual writes.** The second write fails or reorders, and the stores silently diverge.
- **Underestimating operations.** Each new store needs backups, upgrades and expertise.

## Summary

- Relational is the default; pick another family for a specific access pattern it serves better.
- Key-value and wide-column stores are designed from queries; keys are the schema.
- Hot partition keys limit scale; choose high-cardinality keys.
- Keep one source of truth; feed caches and search indexes from it.
- Every extra datastore is an operational commitment.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd ed. (O'Reilly, 2026). The book on this subject; read the data models, storage, replication and partitioning chapters.
- Alex DeBrie, *The DynamoDB Book* (self-published, 2020). How to design for access patterns in a key-value store.
- Giuseppe DeCandia et al., "Dynamo: Amazon's Highly Available Key-value Store", SOSP 2007, [doi:10.1145/1294261.1294281](https://doi.org/10.1145/1294261.1294281).
- Pramod J. Sadalage and Martin Fowler, *NoSQL Distilled* (Addison-Wesley, 2012). Short and still a good overview of the trade-offs.

### Watch

- Martin Kleppmann, [Distributed Systems lecture series](https://www.cl.cam.ac.uk/teaching/2122/ConcDisSys/materials.html) (University of Cambridge, 2020); the course materials page links the recorded lectures. Replication and consistency explained from first principles.

### Reference

- AWS, [Best practices for designing and architecting with DynamoDB](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/best-practices.html).
- Apache Cassandra, [documentation](https://cassandra.apache.org/doc/latest/), section "Data modeling".
- [Jepsen analyses](https://jepsen.io/analyses): independent tests of what distributed databases really guarantee.

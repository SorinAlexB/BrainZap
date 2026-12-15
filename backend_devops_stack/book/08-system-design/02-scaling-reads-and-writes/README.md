# 8.2 Scaling reads and writes

> Track: **Core** · Time: ~20 min · Prerequisites: [8.1 A method for system design](../01-a-method-for-system-design/README.md), [3.4 Caching](../../03-backend-services/04-caching/README.md), [4.5 Replication, partitioning and scaling](../../04-data/05-replication-partitioning-and-scaling/README.md)
>
> You will be able to: pick the next scaling step for a read-heavy or write-heavy path, build read models and fan-out timelines, absorb write spikes with queues and batching, and deal with hot keys and multi-region users.

## Why this matters

Most systems hit one of two walls: too many reads of the same data, or too many writes into one place. The fixes are different, they come in a sensible order, and each adds cost and complexity. Knowing the ladder lets you take the cheapest step that meets the requirement instead of jumping straight to sharding or a new database.

## The essentials

### The read ladder

Climb only as far as the numbers require:

1. **Fix the query.** Indexes, no N+1, select only needed columns, pagination by cursor ([4.2](../../04-data/02-postgres-in-production/README.md)).
2. **Cache.** HTTP caching and a CDN for public content; cache-aside in Redis for hot objects ([3.4](../../03-backend-services/04-caching/README.md)).
3. **Read replicas.** Send reads that tolerate a little staleness to replicas; read-your-writes reads go to the primary.
4. **Read models (CQRS).** Precompute the shape a page needs (a denormalised table, a materialised view, a document) and update it from events or change data capture. Reads become a single key lookup.
5. **Specialised stores.** A search index for text and filters, a columnar store for analytics, each fed from the source of truth ([4.7](../../04-data/07-search/README.md), [4.9](../../04-data/09-streams-batch-and-analytics/README.md)).

### The write ladder

1. **Make each write cheaper.** Fewer indexes on hot tables, smaller transactions, no synchronous side work.
2. **Go asynchronous.** Accept the request, write a minimal record, return 202, and do the rest from a queue ([3.5](../../03-backend-services/05-queues-and-background-jobs/README.md)). Queues also absorb spikes: the database sees a steady rate.
3. **Batch.** Group many small writes (metrics, events, counters) into one insert or a `COPY` every second.
4. **Scale up.** A bigger primary is cheap compared with engineering time.
5. **Partition.** Split by a high-cardinality key (tenant, user) so writes spread across nodes; choose the key from the access patterns ([4.5](../../04-data/05-replication-partitioning-and-scaling/README.md)).
6. **Write-optimised stores.** LSM-tree databases (Cassandra, ScyllaDB, RocksDB-based stores) and logs (Kafka) for very high write rates with simple reads.

### Both together: CQRS with events

```mermaid
flowchart LR
  C[Client]:::client -->|"POST /orders"| W[Write API]:::service
  W -->|"transaction: order + outbox row"| DB[(Primary DB<br/>source of truth)]:::data
  DB -->|"outbox relay or CDC"| Log[[Event log or queue]]:::infra
  Log -->|"OrderPlaced"| P1[Projector: order history view]:::service
  Log -->|"OrderPlaced"| P2[Projector: search index]:::service
  P1 -->|"upsert"| RM[(Read model<br/>key-value or table)]:::data
  P2 -->|"index"| S[(Search)]:::data
  C -->|"GET /me/orders"| R[Read API]:::service
  R -->|"one key lookup"| RM
  P1 -.->|"lag grows"| Lag[Alert on projection lag;<br/>UI shows 'updating']:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Writes go to one source of truth; reads come from views built from its events, so each side scales independently, at the cost of lag you must measure.*

Projections must be idempotent (upsert by id and version) so they can be rebuilt from the log.

### Fan-out: on write or on read

A feed (timeline, activity stream, notifications inbox) can be built two ways:

- **Fan-out on write (push).** When someone posts, write the item into every follower's feed. Reads are one lookup; writes cost one per follower.
- **Fan-out on read (pull).** At read time, gather recent items from everyone the user follows and merge. Writes are cheap; reads are expensive.

Real systems mix them: push for normal accounts, pull for the few accounts with millions of followers, merged at read time. This hybrid is how Twitter described its timeline design in Raffi Krikorian's 2012 talk.

### Hot keys and hot partitions

One celebrity, one huge tenant or one flash sale can overload a single cache key or partition. Remedies: a small in-process cache in front of Redis for the hottest keys; request coalescing so only one request refills a key; splitting a hot counter into N sub-counters summed on read; giving a huge tenant its own partition ([13.1](../../13-saas/01-multi-tenancy/README.md)).

### Users in many regions

Serve static and cacheable content from a CDN first. Then read replicas or read models per region, with writes still going to one home region. Only go multi-primary (writes in several regions) when latency or availability requirements demand it, and accept the conflict-resolution cost ([7.9](../../07-architecture/09-distributed-systems-failures/README.md)).

## In practice

A batched counter that turns thousands of writes per second into one per second (Python, Redis and PostgreSQL):

```python
# request path: O(1) and never touches PostgreSQL
def record_view(redis, article_id: int) -> None:
    redis.hincrby("views:pending", article_id, 1)

# worker, every second
def flush_views(redis, db) -> None:
    pipe = redis.pipeline()
    pipe.hgetall("views:pending")
    pipe.delete("views:pending")
    pending, _ = pipe.execute()          # MULTI/EXEC: read and clear atomically
    if not pending:
        return
    rows = [(int(k), int(v)) for k, v in pending.items()]
    db.executemany(
        "UPDATE articles SET views = views + %s WHERE id = %s",
        [(v, k) for k, v in rows],
    )
```

If the worker crashes between the read and the update, those views are lost; for counters that is usually acceptable, for money it is not ([4.6](../../04-data/06-transactions-and-consistency/README.md)).

## Production checklist

- [ ] The read/write ratio and peak rates of each hot path are known.
- [ ] Each scaling step taken is the cheapest that meets the requirement, recorded with its reason.
- [ ] Replica lag and projection lag are measured and alerted on.
- [ ] Projections are idempotent and can be rebuilt from the log or the source.
- [ ] Hot keys are detected (top keys in Redis, per-partition load) before they cause incidents.

## Common mistakes

- **Sharding first.** It is the most expensive step; queries, caching, replicas and a bigger machine usually come first.
- **Read-your-writes surprises.** A user saves and the page, served from a replica, shows the old value.
- **Synchronous everything.** Emails, PDFs and webhooks inside the request make writes slow and fragile.
- **Fan-out on write for celebrities.** One post becomes millions of writes and the queue backs up.
- **Ignoring rebuilds.** A read model that cannot be rebuilt becomes a second, drifting source of truth.

## Summary

- Reads: fix queries, cache, replicas, read models, specialised stores.
- Writes: cheaper writes, async with queues, batching, scale up, partition, write-optimised stores.
- CQRS separates the write source of truth from read views built from events.
- Feeds mix fan-out on write and on read; hot keys need special handling.
- Go multi-region for reads first, writes only when required.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd edition (O'Reilly, 2026). Chapters on replication, partitioning and derived data.
- Rajesh Nishtala and colleagues, [Scaling Memcache at Facebook](https://www.usenix.org/conference/nsdi13/technical-sessions/presentation/nishtala) (NSDI 2013).
- Martin Fowler, [CQRS](https://martinfowler.com/bliki/CQRS.html).
- AWS Builders' Library, [Caching challenges and strategies](https://aws.amazon.com/builders-library/caching-challenges-and-strategies/).

### Watch

- Raffi Krikorian, [Timelines at Scale](https://www.infoq.com/presentations/Twitter-Timeline-Scalability) (QCon San Francisco 2012, InfoQ).

### Reference

- The ML/AI book in this repository: [Replication](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/05-replication) with runnable examples.

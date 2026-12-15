# 4.9 Streams, batch and analytics storage

> Track: **Deep** · Time: ~20 min · Prerequisites: [3.5 Queues and background jobs](../../03-backend-services/05-queues-and-background-jobs/README.md), [4.8 Schema evolution and change data capture](../08-schema-evolution-and-cdc/README.md)
>
> You will be able to: tell a queue from a log, use Kafka-style topics, partitions and consumer groups correctly, reason about event time, windows and exactly-once claims, choose between batch and stream processing, and keep analytics out of the production database with a warehouse or lakehouse.

## Why this matters

Sooner or later someone asks for a dashboard of revenue by region, a real-time fraud check, or a feed of events for another team. Running those queries on the production database slows the product; copying data by hand gives wrong numbers. Logs, stream processors and columnar analytics stores are the standard answer, and they come with their own traps: ordering only within partitions, late events, duplicate delivery and costly scans.

## The essentials

### Queue or log

- A **queue** (SQS, RabbitMQ) hands each message to one consumer and deletes it once acknowledged. Good for jobs ([3.5](../../03-backend-services/05-queues-and-background-jobs/README.md)).
- A **log** (Apache Kafka, Redpanda, Amazon Kinesis, Pulsar) appends records durably and keeps them for a retention period. Many independent consumers read at their own offsets and can replay from the past. Good for events many systems need, CDC streams and analytics feeds.

### How a log scales

```mermaid
flowchart LR
  P1[Order service]:::service -->|"key = order_id"| T
  P2[Payment service]:::service -->|"key = order_id"| T
  subgraph T["Topic orders.events"]
    Pa[(Partition 0)]:::data
    Pb[(Partition 1)]:::data
    Pc[(Partition 2)]:::data
  end
  subgraph G1["Consumer group: search-indexer"]
    C1[Consumer A: p0, p1]:::service
    C2[Consumer B: p2]:::service
  end
  subgraph G2["Consumer group: analytics-loader"]
    C3[Consumer C: p0, p1, p2]:::service
  end
  Pa -->|"offset 1042"| C1
  Pb -->|"offset 877"| C1
  Pc -->|"offset 903"| C2
  Pa -->|"own offsets"| C3
  Pb --> C3
  Pc --> C3
  C3 -->|"micro-batches"| WH[(Warehouse or lakehouse)]:::data
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
```

*Records with the same key land in the same partition and stay in order; each consumer group reads every partition independently, and within a group each partition has one consumer.*

- **Ordering** is guaranteed only within a partition. Choose the key so that everything that must stay ordered (all events of one order) shares it.
- **Parallelism** is capped by the partition count: a group cannot have more active consumers than partitions.
- **Hot keys** overload one partition; spread very hot keys or handle them separately.
- **Offsets** are committed after processing. Commit too early and a crash loses records; too late and records are processed twice. Plan for at-least-once and make consumers idempotent.
- **"Exactly once"** in Kafka means transactional read-process-write within Kafka. Effects outside it (emails, payments, external databases) still need idempotency keys or transactional upserts.
- **Retention and compaction**: time- or size-based retention for event streams; log compaction (keep the latest value per key) for changelog topics.

### Stream processing: time is hard

Stream processors (Kafka Streams, Apache Flink, Spark Structured Streaming, managed services) compute continuously: counts per minute, joins between streams, fraud scores. Key ideas:

- **Event time vs processing time.** Aggregate by when things happened, not when they arrived; mobile clients and retries deliver late.
- **Windows**: tumbling (fixed, non-overlapping), hopping or sliding, and session windows.
- **Watermarks** estimate how complete the data is for a time; late events after the watermark are dropped, sent to a side output, or trigger corrections.
- **State** (counts, joins) is checkpointed so a restarted job resumes without double counting.

### Batch is still the default for analytics

Most reporting is fine an hour or a day late, and batch is simpler and cheaper: load data into a **warehouse** (Snowflake, BigQuery, Redshift, ClickHouse) or a **lakehouse** (Parquet files in object storage with an open table format such as Apache Iceberg or Delta Lake, queried by engines like Trino, Spark or DuckDB), then transform with SQL models (dbt) on a schedule (Airflow, Dagster). Columnar storage reads only the columns a query needs and compresses well, which is why `SUM(amount) GROUP BY region` over a billion rows takes seconds there and minutes in PostgreSQL.

Typical pipeline: CDC or event streams land raw data, transformations build cleaned and modelled tables (often called bronze, silver and gold layers), and dashboards read the modelled tables. Data contracts, tests on freshness and row counts, and lineage keep numbers trustworthy.

### When to stream

Stream when the value decays in seconds or minutes: fraud and abuse detection, live operational dashboards, alerts, personalisation, or feeding other online systems. Otherwise, batch. The ML/AI book covers both in depth ([batch processing](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/09-batch-processing), [stream processing](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/10-stream-processing), [analytics storage](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/18-analytics-storage-and-data-warehouses)).

## In practice

An idempotent Kafka consumer that commits after a transactional upsert (Python, confluent-kafka and psycopg):

```python
consumer = Consumer({"bootstrap.servers": BROKERS, "group.id": "order-totals",
                     "enable.auto.commit": False, "auto.offset.reset": "earliest"})
consumer.subscribe(["orders.events"])

while True:
    msg = consumer.poll(1.0)
    if msg is None or msg.error():
        continue
    event = json.loads(msg.value())
    with db.transaction():
        # dedupe on event id: replays and redeliveries change nothing
        inserted = db.execute(
            "INSERT INTO processed_events(event_id) VALUES (%s) ON CONFLICT DO NOTHING RETURNING 1",
            (event["id"],)).fetchone()
        if inserted:
            db.execute("UPDATE region_totals SET amount = amount + %s WHERE region = %s",
                       (event["amount"], event["region"]))
    consumer.commit(message=msg, asynchronous=False)   # only after the effect is durable
```

## Production checklist

- [ ] Queues for jobs, logs for shared events and replay; the choice is written down.
- [ ] Partition keys preserve the ordering the business needs; partition counts allow future consumers.
- [ ] Consumers commit after durable effects and are idempotent; lag per group is alerted.
- [ ] Stream jobs aggregate by event time with explicit late-data handling.
- [ ] Analytics runs on a warehouse or lakehouse, not the production primary.
- [ ] Pipelines have tests for freshness, volume and schema, with owners and lineage.

## Common mistakes

- **Expecting global ordering.** Records with different keys in different partitions interleave.
- **Auto-commit before processing.** A crash loses records silently.
- **Trusting "exactly once" for side effects.** The email still goes out twice without idempotency.
- **Streaming everything.** A nightly batch would be cheaper, simpler and just as useful.
- **Analytics on the primary.** A heavy report slows checkout for every user.

## Summary

- Queues distribute jobs; logs keep ordered, replayable events for many consumers.
- Ordering holds per partition; parallelism is bounded by partitions; consumers must be idempotent.
- Stream processing needs event time, windows, watermarks and checkpointed state.
- Batch into a warehouse or lakehouse is the default for analytics; stream when value decays fast.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Tyler Akidau, Slava Chernyak and Reuven Lax, *Streaming Systems* (O'Reilly, 2018).
- Tyler Akidau, [The world beyond batch: Streaming 101](https://www.oreilly.com/radar/the-world-beyond-batch-streaming-101/) (O'Reilly Radar).
- Jay Kreps, [The Log: what every software engineer should know about real-time data's unifying abstraction](https://engineering.linkedin.com/distributed-systems/log-what-every-software-engineer-should-know-about-real-time-datas-unifying) (LinkedIn Engineering, 2013).
- Joe Reis and Matt Housley, *Fundamentals of Data Engineering* (O'Reilly, 2022).

### Watch

- Tyler Akidau on stream processing with Apache Beam, [InfoQ presentation](https://www.infoq.com/presentations/stream-apache-beam).

### Reference

- [Apache Kafka documentation](https://kafka.apache.org/documentation/), [Apache Flink](https://flink.apache.org/), [Apache Iceberg](https://iceberg.apache.org/), [DuckDB](https://duckdb.org/), [dbt](https://docs.getdbt.com/).

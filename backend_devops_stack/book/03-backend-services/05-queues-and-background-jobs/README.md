# 3.5 Queues, background jobs and event logs

> Track: **Core** · Time: ~20 min · Prerequisites: [4.2 Relational databases in production](../../04-data/02-postgres-in-production/README.md), [1.6 Concurrency, parallelism and async I/O](../../01-foundations/06-concurrency-and-async-io/README.md)
>
> You will be able to: decide what to move out of the request path, choose between a job queue, a message broker and an event log, make consumers idempotent, and handle retries, poison messages and backlogs.

## Why this matters

Sending an email, resizing an image or calling a slow partner API inside an HTTP request makes the request slow and fragile. Moving that work to a queue makes the API fast and lets the work retry on its own schedule. But queues bring their own failure modes: duplicate deliveries, messages that crash every consumer, and backlogs that grow silently for hours until someone notices that "order confirmed" emails arrive a day late.

## The essentials

### What to move out of the request path

Work that is slow, unreliable, or not needed for the response: emails and notifications, image and video processing, webhooks (chapter 3.3), reports, calls to third parties, search index updates. Return `202 Accepted` with a status URL when the client needs to follow the result.

### Three kinds of tools

| Kind | Examples | Model | Use for |
| --- | --- | --- | --- |
| Job queue | Sidekiq, Celery, BullMQ, a Postgres table with `SKIP LOCKED` | Tasks with retries, scheduling, priorities | Background work inside one application |
| Message broker | RabbitMQ, Amazon SQS, NATS | Messages delivered to consumers and removed when acknowledged | Work distribution and commands between services |
| Event log | Apache Kafka, Redpanda, Amazon Kinesis | Append-only, partitioned, retained log; consumers track their own offset | Event streams many consumers read independently, replay, high throughput |

A broker deletes a message once it is processed. A log keeps every event for a retention period; a new consumer can start from the beginning, and a buggy consumer can rewind and reprocess.

### Delivery guarantees

- **At-most-once**: acknowledge before processing; a crash loses the message.
- **At-least-once**: acknowledge after processing; a crash means redelivery and duplicates. This is the practical default.
- **Exactly-once** end to end does not exist across arbitrary systems; what exists is at-least-once delivery plus **idempotent processing**. (Kafka's "exactly-once semantics" covers reads and writes within Kafka transactions, not side effects such as sending an email.)

### Idempotent consumers

Give every message a unique ID. The consumer records processed IDs in the same database transaction as its effect, and skips IDs it has seen. Or make the effect naturally idempotent (`UPSERT`, "set status to shipped" rather than "toggle").

### Retries, backoff and dead letters

```mermaid
flowchart LR
  P[Producer]:::service -->|"publish job"| Q[[Main queue]]:::infra
  Q -->|"deliver"| C[Consumer]:::service
  C -->|"success: ack"| Done[Done]:::note
  C -->|"transient failure"| RT["Retry after backoff<br/>1s, 2s, 4s... plus jitter"]:::service
  RT -->|"attempt < N"| Q
  C -->|"attempt = N or permanent error"| DLQ[[Dead-letter queue]]:::risk
  DLQ -->|"alert"| H[Human inspects, fixes, replays]:::note
  H -->|"replay"| Q
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Transient failures are retried with growing delays; messages that keep failing move aside to a dead-letter queue instead of blocking the consumer.*

Transient failures (timeouts, 503s) deserve retries with exponential backoff and jitter. Permanent failures (bad data) do not: a message that fails every time is a **poison message** and blocks or burns the consumer. After N attempts, move it to a **dead-letter queue** (DLQ), alert, and give humans a way to inspect and replay.

### Ordering

Most brokers give no global order. Kafka orders messages within a partition only; choose the partition key (for example the order ID) so that events for one entity stay in order. Retries can still reorder; include a version or timestamp so consumers can ignore stale events.

### Backlogs and lag

The most important queue metric is **age of the oldest message** (or consumer lag in a log). Queue length alone misleads: 10,000 messages may be one second of work or one day. Alert on age. Autoscale consumers on lag, within what downstream systems can take.

### Visibility timeout

In SQS-like queues, a received message is hidden for a visibility timeout; if not deleted in time, it reappears for another consumer. Set the timeout longer than the processing time, or extend it while working, or the same message is processed twice in parallel.

### A queue in your database

For modest volumes, a jobs table in PostgreSQL is a good queue: transactional with your data (no dual write), easy to inspect, no new infrastructure. Workers claim jobs with `SELECT ... FOR UPDATE SKIP LOCKED`.

```sql
WITH next AS (
  SELECT id FROM jobs
  WHERE status = 'queued' AND run_at <= now()
  ORDER BY run_at
  LIMIT 10
  FOR UPDATE SKIP LOCKED
)
UPDATE jobs SET status = 'running', attempts = attempts + 1, locked_at = now()
FROM next WHERE jobs.id = next.id
RETURNING jobs.*;
```

## Production checklist

- [ ] Slow or unreliable work is off the request path.
- [ ] Every message has a unique ID; consumers are idempotent.
- [ ] Retries use exponential backoff with jitter and a maximum attempt count.
- [ ] Poison messages go to a dead-letter queue, with an alert and a replay tool.
- [ ] Age of oldest message (or consumer lag) is monitored and alerted on.
- [ ] Partition keys preserve per-entity ordering where it matters.
- [ ] Visibility timeouts exceed processing time.
- [ ] Message schemas are versioned and evolve compatibly.

## Common mistakes

- **Assuming exactly-once.** Duplicates arrive; non-idempotent consumers double-send emails or double-charge.
- **Infinite retries of poison messages.** One bad message stalls a partition forever.
- **Alerting on queue length instead of age.** You notice backlogs hours late.
- **Publishing an event after commit without an outbox.** A crash between commit and publish loses the event (chapter 7.7).
- **Consumers that scale faster than the database.** Autoscaling on lag overloads what the consumers write to.

## Summary

- Move slow, unreliable work to background processing; return 202 when the client must follow up.
- Job queues for app tasks, brokers for work distribution, logs (Kafka) for replayable event streams.
- At-least-once delivery plus idempotent consumers is the practical "exactly-once".
- Backoff with jitter for transient errors; dead-letter queues for poison messages.
- Alert on the age of the oldest message, not the length of the queue.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Gregor Hohpe and Bobby Woolf, *Enterprise Integration Patterns* (Addison-Wesley, 2003), and its [website](https://www.enterpriseintegrationpatterns.com/). The vocabulary of messaging: channels, dead letters, idempotent receivers.
- Jay Kreps, [The Log: What every software engineer should know about real-time data's unifying abstraction](https://engineering.linkedin.com/distributed-systems/log-what-every-software-engineer-should-know-about-real-time-datas-unifying) (LinkedIn Engineering, 2013).
- Gwen Shapira, Todd Palino, Rajini Sivaram and Krit Petty, *Kafka: The Definitive Guide*, 2nd ed. (O'Reilly, 2021).
- Ben Stopford, *Designing Event-Driven Systems* (O'Reilly, 2018), a free e-book from Confluent.
- AWS, [Avoiding insurmountable queue backlogs](https://builder.aws.com/content/3EuRcgkTP1MI0c7zM8W6HL3WIqA/avoiding-insurmountable-queue-backlogs) (Amazon Builders' Library).

### Watch

- Confluent Developer, [free courses](https://developer.confluent.io/courses/), starting with "Apache Kafka 101": short video lessons with hands-on exercises.

### Reference

- RabbitMQ, [Tutorials](https://www.rabbitmq.com/tutorials) and [Reliability guide](https://www.rabbitmq.com/docs/reliability).
- Amazon SQS, [Developer Guide](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/welcome.html), especially visibility timeout and dead-letter queues.
- [Apache Kafka documentation](https://kafka.apache.org/documentation/).
- PostgreSQL, [SELECT ... FOR UPDATE SKIP LOCKED](https://www.postgresql.org/docs/current/sql-select.html#SQL-FOR-UPDATE-SHARE).

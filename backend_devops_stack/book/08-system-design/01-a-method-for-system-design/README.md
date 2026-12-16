# 8.1 A method for system design

> Track: **Core** · Time: ~20 min · Prerequisites: [7.1 Architecture characteristics and trade-offs](../../07-architecture/01-characteristics-and-trade-offs/README.md), Parts 3 and 4
>
> You will be able to: take a vague product ask to a reviewed design with a repeatable six-step method, turn requirements into numbers with back-of-the-envelope estimates, walk a request through a high-level design, and find what breaks first.

## Why this matters

Designing a system is where the whole of this cookbook comes together, and it is how backend, platform and architect roles are judged, in design reviews at work and in interviews. Both reward the same habits: clear requirements, numbers instead of adjectives, a design you can walk through request by request, and trade-offs said out loud. A method makes those habits automatic, so the unfamiliar problem gets the same discipline as the familiar one.

## The essentials

### The six steps

```mermaid
flowchart TD
  R["1. Requirements<br/>use cases, scale, latency,<br/>consistency, cost"]:::note --> E["2. Estimate<br/>RPS, read/write ratio,<br/>storage, bandwidth"]:::service
  E --> A["3. API and data model<br/>endpoints, events,<br/>access patterns"]:::service
  A --> H["4. High-level design<br/>walk one request end to end"]:::service
  H --> D["5. Deep-dive<br/>the 2 or 3 hardest parts"]:::service
  D --> F["6. Failures and growth<br/>what breaks at 10x,<br/>what happens when X dies"]:::risk
  F -.->|"a requirement is not met:<br/>revisit"| H
  F --> Out["Design doc and ADRs (7.10)"]:::data
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The loop from failures back to the design is the step most people skip, and the one reviewers care about most.*

1. **Requirements.** Three to five core use cases, and the non-functional ones as numbers: users and requests, latency targets (p99), availability, consistency per operation, durability, data retention, security and compliance, budget. Also say what is out of scope.
2. **Estimate.** Average and peak requests per second, read/write ratio, item size, storage growth, bandwidth. Round to powers of ten.
3. **API and data model.** The main endpoints or events, the main entities, and, most important, their access patterns ("get a user's last 50 orders, newest first").
4. **High-level design.** Clients, edge (CDN, load balancer, gateway), services, data stores, caches, queues. Then walk one read and one write through it, naming each hop.
5. **Deep-dive** on what is hardest for this problem: the hot read path, the largest store, the consistency boundary, an external dependency.
6. **Failures and growth.** For every box: what happens when it is slow or dead? What saturates first at 10x? How is it deployed, observed and recovered?

### Estimation that is good enough

Useful constants: about 10⁵ seconds per day; 1 million requests per day is about 12 per second on average, with peaks 2 to 10 times that; a round trip inside a zone is about half a millisecond, across an ocean about 100 ms; an SSD random read is about 100 µs. A single well-tuned PostgreSQL instance handles thousands to tens of thousands of simple queries per second and Redis on the order of 100,000 operations per second, but these depend heavily on hardware and queries: measure yours ([12.4](../../12-operations/04-performance-and-capacity/README.md)).

The point of the estimate is a decision: "40 writes per second fits one primary with room to spare" or "200 TB a year rules out one node".

### Requirements that change the design

Ask the questions whose answers change the boxes:

| Question | Why it matters |
| --- | --- |
| Read/write ratio? | Read-heavy suggests caches and replicas; write-heavy suggests queues and partitioning ([8.2](../02-scaling-reads-and-writes/README.md)) |
| Can this read be stale, and for how long? | Decides cache TTLs, replicas, eventual consistency |
| What must never be lost or duplicated? | Durable writes, idempotency, transactions ([4.6](../../04-data/06-transactions-and-consistency/README.md)) |
| Who are the users and where? | Regions, CDN, data residency |
| How fast must it be, and at which percentile? | Synchronous vs asynchronous paths |
| What does it cost per month at today's load and at 10x? | Rules out designs that do not pay |

### Saying trade-offs

Use the form "X because Y, at the cost of Z": "A queue between checkout and email, because email outages must not fail checkouts, at the cost of receipts arriving seconds late". Reviewers look for this reasoning more than for any technology name.

## In practice

A worked example: notifications for the orders SaaS.

- **Requirements.** Send email and in-app notifications on order events; 2 million notifications a day; in-app within 5 seconds p99; email within a minute; never send the same email twice; users can mute types.
- **Estimate.** 2 × 10⁶ / 10⁵ ≈ 20 per second average, about 200 at peak. Each record about 1 KB: 2 GB a day, so keep 90 days hot (180 GB) and archive the rest.
- **API and data.** Event in: `OrderShipped {orderId, userId}`. API out: `GET /me/notifications?cursor=`. Table `notifications(user_id, created_at, id, type, payload, read_at)`, indexed on `(user_id, created_at desc)`.
- **High-level design.** Order service writes events through an outbox ([7.7](../../07-architecture/07-data-consistency-across-services/README.md)) to a queue; a notification worker checks preferences, writes the row, pushes in-app over WebSockets or server-sent events, and enqueues email; an email worker calls the provider with an idempotency key.
- **Deep-dive.** Exactly-once effect on email: consumer dedupe on `(event_id, channel)` with a unique constraint.
- **Failures.** Email provider down: retries with backoff and a dead-letter queue, in-app still works. Worker crash: at-least-once delivery plus dedupe. 10x: partition the queue by `user_id`; the table by month.

## Production checklist

- [ ] Requirements include numbers for scale, latency percentile, availability and cost.
- [ ] Estimates are written next to the decisions they drive.
- [ ] Access patterns are listed before choosing data stores.
- [ ] One read and one write are walked through the design hop by hop.
- [ ] Each component has a stated failure behaviour, and the 10x bottleneck is named.
- [ ] The design ends as a design doc with ADRs.

## Common mistakes

- **Jumping to boxes.** Drawing Kafka and Kubernetes before knowing the load or the use cases.
- **Adjectives instead of numbers.** "Highly scalable" designs for nothing in particular.
- **Designing for a scale you will never reach.** A shard map for 40 writes a second is pure cost.
- **Ignoring failure and operations.** A design is not done until you know what happens when each part dies.
- **Hiding trade-offs.** Every choice costs something; saying so is what builds trust.

## Summary

- Requirements, estimate, API and data, high-level design, deep-dive, failures: in that order, looping back as needed.
- Estimates exist to make decisions; round hard and say what they rule in or out.
- Access patterns drive data store choice.
- State trade-offs as "X because Y, at the cost of Z".
- Practise on classic problems in [15.2](../../15-capstone/02-system-design-practice/README.md).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd edition (O'Reilly, 2026).
- Alex Xu, *System Design Interview: An Insider's Guide*, volume 1 (2020), and with Sahn Lam, volume 2 (2022).
- Donne Martin, [The System Design Primer](https://github.com/donnemartin/system-design-primer).
- The ML/AI book in this repository: [A method for system design](https://github.com/SorinAlexB/BrainZap/blob/main/ml_ai_stack/book/15-system-design/11-system-design-method/README.md), with runnable estimates.

### Watch

- ByteByteGo, [YouTube channel](https://www.youtube.com/@ByteByteGo): short system design explainers.

### Reference

- Colin Scott, [Latency Numbers Every Programmer Should Know](https://colin-scott.github.io/personal_website/research/interactive_latency.html) (interactive, based on Jeff Dean's numbers).

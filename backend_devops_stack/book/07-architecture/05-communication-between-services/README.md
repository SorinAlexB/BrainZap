# 7.5 Communication between services

> Track: **Core** · Time: ~15 min · Prerequisites: [7.3 Monolith first, and finding service boundaries](../03-monolith-first-and-service-boundaries/README.md), [3.5 Queues, background jobs and event logs](../../03-backend-services/05-queues-and-background-jobs/README.md)
>
> You will be able to: choose synchronous or asynchronous communication for each interaction, use events without creating hidden coupling, decide between orchestration and choreography, and evolve message contracts safely.

## Why this matters

How services talk decides how failures spread. If checkout synchronously calls five services, checkout's availability is the product of theirs and its latency is their sum. If services instead react to events, the system keeps working when one consumer is down, but now nobody can see the whole business process in one place and data is eventually consistent. Most real systems need both, chosen per interaction.

## The essentials

### Synchronous versus asynchronous

| | Synchronous (HTTP, gRPC) | Asynchronous (messages, events) |
| --- | --- | --- |
| Caller waits for the answer | Yes | No |
| Temporal coupling | Both must be up at the same time | Consumer can be down; messages wait |
| Latency | Adds up along the call chain | Caller returns fast; work completes later |
| Consistency | Immediate answer | Eventually consistent |
| Debugging | Request traces are straightforward | Needs correlation IDs and tooling |
| Good for | Queries, and commands that need an immediate answer | Notifications, workflows, fan-out, decoupling, smoothing load |

Rule of thumb: use synchronous calls for queries the user is waiting on, and for commands whose result the caller needs immediately. Use asynchronous messaging for everything that can happen after the response, and for telling others that something happened.

### Commands and events

- A **command** asks one specific service to do something: `ReserveStock`. It can be rejected. Sender and receiver know each other.
- An **event** states a fact that already happened: `OrderPlaced`. The publisher does not know or care who listens. Name events in the past tense.

Events decouple publishers from consumers, but the event schema becomes a public contract. Kinds of event payload:

- **Notification**: "order 91 was placed"; consumers call back for details (more calls, always fresh data).
- **Event-carried state transfer**: the event includes the data consumers need (fewer calls, consumers keep local copies, larger events).

### Orchestration and choreography

A business process that spans services (place order, reserve stock, take payment, ship) can be coordinated two ways:

```mermaid
flowchart TB
  subgraph Orchestration
    O[Order workflow]:::service -->|"command: ReserveStock"| I1[Inventory]:::service
    O -->|"command: CapturePayment"| P1[Payments]:::service
    O -->|"command: CreateShipment"| S1[Shipping]:::service
    P1 -.->|"failed: workflow compensates"| O
  end
  subgraph Choreography
    I2[Inventory]:::service -->|"event: StockReserved"| P2[Payments]:::service
    P2 -->|"event: PaymentCaptured"| S2[Shipping]:::service
    P2 -.->|"event: PaymentFailed, others react"| I2
  end
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
```

*Orchestration keeps the process and its failure handling in one place; choreography spreads it across services reacting to events.*

- **Orchestration**: one component (often a workflow engine such as Temporal, or a state machine in the owning service) tells each participant what to do and tracks progress. The process is visible in one place and easy to change; the orchestrator is a central dependency.
- **Choreography**: each service reacts to others' events. Loosely coupled and simple for short flows; long flows become hard to follow and change ("what happens after PaymentCaptured?" requires reading every consumer).

Use choreography for simple fan-out ("when an order is placed, send an email and update analytics") and orchestration for multi-step business processes with compensation (chapter 7.7).

### Avoid long synchronous chains

A → B → C → D synchronously multiplies failure probability and adds latencies, and a slow D ties up threads in A, B and C. Remedies: keep a local copy of data you need (fed by events), merge services that always call each other, or move steps to asynchronous processing.

### Contracts and evolution

Every API and event schema is a contract. Use explicit schemas (OpenAPI, Protobuf, Avro or JSON Schema with a schema registry for events), make only backward-compatible changes (add optional fields; never remove or repurpose), and check compatibility in CI. Version event types when you must break them (`OrderPlaced.v2`) and publish both during the transition.

### Correlation

Propagate a trace context (W3C `traceparent`) in HTTP headers and in message headers, so one business transaction can be followed across synchronous and asynchronous hops (chapter 12.1).

## Production checklist

- [ ] Each interaction is deliberately synchronous or asynchronous, and the choice is documented.
- [ ] No user-facing request depends on a synchronous chain more than two or three services deep.
- [ ] Events are past-tense facts with versioned, registered schemas; compatibility is checked in CI.
- [ ] Multi-step business processes have one visible owner (an orchestrator or a documented choreography).
- [ ] Trace context propagates through HTTP and message headers.
- [ ] Consumers tolerate duplicates, delays and out-of-order events.

## Common mistakes

- **Synchronous everything.** One slow service makes every caller slow.
- **Events as remote procedure calls.** Publishing `SendEmailToCustomer` and waiting for a reply event is a command in disguise, with none of the benefits.
- **Leaking internal models in events.** Consumers start depending on your table layout.
- **Choreography for complex workflows.** Nobody can answer "where is order 91 stuck?".
- **No schema for events.** A producer change silently breaks consumers.

## Summary

- Synchronous for queries and commands the caller must wait for; asynchronous for everything else.
- Commands ask a specific service to act; events announce facts to anyone listening.
- Orchestration makes processes visible; choreography decouples simple fan-outs.
- Avoid deep synchronous call chains: keep local copies, merge, or go asynchronous.
- Treat every API and event schema as a versioned contract checked in CI.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Sam Newman, *Building Microservices*, 2nd ed. (O'Reilly, 2021), chapters on communication styles and workflow.
- Martin Fowler, [What do you mean by "Event-Driven"?](https://martinfowler.com/articles/201701-event-driven.html) (2017). Event notification, event-carried state transfer, event sourcing, CQRS.
- Ben Stopford, *Designing Event-Driven Systems* (O'Reilly, 2018), free from Confluent.
- Gregor Hohpe and Bobby Woolf, *Enterprise Integration Patterns* (Addison-Wesley, 2003).

### Watch

- Martin Fowler, "The Many Meanings of Event-Driven Architecture" (GOTO 2017), on the [GOTO Conferences YouTube channel](https://www.youtube.com/@GOTO-). The talk version of the article above.

### Reference

- [CloudEvents specification](https://cloudevents.io/) (CNCF): a common envelope for event metadata.
- [AsyncAPI](https://www.asyncapi.com/): OpenAPI's counterpart for describing event-driven APIs.
- [Temporal documentation](https://docs.temporal.io/): durable workflow orchestration.

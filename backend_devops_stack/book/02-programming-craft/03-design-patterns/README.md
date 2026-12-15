# 2.3 Design patterns that still matter

> Track: **Core** · Time: ~20 min · Prerequisites: [2.2 Design principles: SOLID, coupling and cohesion](../02-design-principles/README.md)
>
> You will be able to: recognise the dozen classic patterns you will meet in backend code, use strategy, adapter, decorator, observer and builder where they simplify a design, and tell when a pattern is ceremony that a function or a language feature already covers.

## Why this matters

Patterns are a shared vocabulary. "Wrap the client in a retrying decorator" or "add an adapter for the new provider" is a full design discussion in one sentence. They also appear in every framework you use: middleware is a chain of responsibility, an ORM session is a unit of work, a dependency-injection container is a factory. Knowing the names lets you read frameworks faster and design with less code.

## The essentials

### The patterns worth knowing, by job

| Family | Pattern | Job in a backend service |
| --- | --- | --- |
| Creational | **Factory** | Choose and build the right implementation from config ("which storage backend?") |
|  | **Builder** | Assemble complex objects step by step (queries, test data, HTTP requests) |
|  | Singleton | One shared instance. Prefer one instance created in the composition root and injected |
| Structural | **Adapter** | Make a vendor SDK fit the interface your code owns |
|  | **Decorator** | Add retries, caching, metrics or logging around an object without changing it |
|  | Facade | One simple interface in front of a messy subsystem |
|  | Proxy | Stand in for an object: lazy loading, access control, remote calls |
| Behavioural | **Strategy** | Swap an algorithm: pricing rules, tax rules, retry policies |
|  | **Observer / publish-subscribe** | Tell many listeners that something happened (domain events) |
|  | Chain of responsibility | Middleware pipelines: auth, rate limit, logging, handler |
|  | Command | A request as an object: queue it, log it, undo it |
|  | State | An object whose behaviour depends on its state (order lifecycle) |
|  | Template method | A fixed algorithm with overridable steps (often better as strategy) |

The bold ones are the ones you will write yourself most weeks.

### Decorators: the backend workhorse

```mermaid
flowchart LR
  UC[Use case]:::service -->|"charge()"| M[MetricsGateway]:::note
  M -->|"charge()"| R[RetryingGateway]:::service
  R -->|"charge()"| C[CircuitBreakerGateway]:::service
  C -->|"charge()"| S[StripeAdapter]:::infra
  S -->|"HTTPS"| API[(Payment provider API)]:::data
  C -.->|"open circuit: fail fast"| UC
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Each layer implements the same interface and adds one concern; the use case never knows retries or breakers exist, and the order of layers is a deliberate choice.*

Order matters: metrics outside the retry count one logical call; inside, they count every attempt. Retries outside the circuit breaker stop as soon as it opens.

### Patterns in modern languages

Many patterns shrink to a language feature:

- **Strategy** is often just a function passed as an argument.
- **Observer** is an event emitter, a channel, or a message bus.
- **Command** is a dataclass or record you put on a queue.
- **Iterator** is built into every language.
- **Decorator** in Python (`@retry`) and middleware in web frameworks are the same idea applied to functions.

Use the simplest form that keeps the change local.

### Patterns at service scale

The same ideas recur between services, with new names: an **API gateway** is a facade, an **anti-corruption layer** is an adapter around another team's model, a **saga** is a sequence of commands with compensations, **outbox** plus a message broker is observer across processes ([7.7](../../07-architecture/07-data-consistency-across-services/README.md)).

## In practice

Strategy and a state machine for order status, where the allowed transitions are data, not scattered `if`s:

```python
from enum import Enum

class Status(Enum):
    PENDING = "pending"; PAID = "paid"; SHIPPED = "shipped"; CANCELLED = "cancelled"

ALLOWED = {
    Status.PENDING: {Status.PAID, Status.CANCELLED},
    Status.PAID: {Status.SHIPPED, Status.CANCELLED},
    Status.SHIPPED: set(),
    Status.CANCELLED: set(),
}

class Order:
    def __init__(self, status=Status.PENDING):
        self.status = status

    def move_to(self, new: Status) -> None:
        if new not in ALLOWED[self.status]:
            raise ValueError(f"cannot go from {self.status.value} to {new.value}")
        self.status = new

# Strategy as plain functions, chosen by a small factory
def flat_shipping(order) -> int: return 499
def free_over_50(order) -> int: return 0 if order.total_cents >= 5000 else 499
SHIPPING = {"flat": flat_shipping, "free_over_50": free_over_50}
shipping_rule = SHIPPING[config.shipping_rule]
```

## Production checklist

- [ ] Vendor SDKs are wrapped in adapters behind interfaces the service owns.
- [ ] Cross-cutting concerns (retries, metrics, caching) are decorators or middleware, not copied into each call site.
- [ ] Lifecycles with rules (orders, subscriptions) are explicit state machines with tested transitions.
- [ ] Shared instances are created once at startup and injected, not global singletons.
- [ ] Each pattern in the code has a reason a reviewer can name.

## Common mistakes

- **Pattern hunting.** An `AbstractShippingStrategyFactoryProvider` for one shipping rule. Start with a function; introduce the pattern when a second case appears.
- **Global singletons.** Hidden dependencies, impossible tests, and state shared between requests.
- **Decorators in the wrong order.** Retrying outside a cache, or counting metrics per attempt when you meant per call.
- **Deep template-method hierarchies.** Hard to follow; prefer composing strategies.

## Summary

- Patterns are vocabulary: factory, builder, adapter, decorator, strategy and observer cover most daily needs.
- Decorators add retries, caching and metrics without touching business code; order the layers deliberately.
- In modern languages many patterns are just functions, events or records.
- The same patterns reappear between services as gateways, anti-corruption layers, sagas and outboxes.
- Introduce a pattern when it keeps a real change local, not before.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Erich Gamma, Richard Helm, Ralph Johnson and John Vlissides, *Design Patterns: Elements of Reusable Object-Oriented Software* (Addison-Wesley, 1994). The original catalogue.
- Eric Freeman and Elisabeth Robson, *Head First Design Patterns*, 2nd edition (O'Reilly, 2020). The friendliest introduction.
- Martin Fowler, *Patterns of Enterprise Application Architecture* (Addison-Wesley, 2002). Repository, unit of work, data mapper and other patterns behind every ORM.

### Watch

- Christopher Okhravi, "Design Patterns" video series on YouTube: one pattern per video, with the motivating problem first.

### Reference

- [Refactoring Guru: design patterns](https://refactoring.guru/design-patterns), with examples in many languages.
- Brandon Rhodes, [python-patterns.guide](https://python-patterns.guide/).

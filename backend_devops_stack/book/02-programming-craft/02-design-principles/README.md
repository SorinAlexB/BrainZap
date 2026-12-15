# 2.2 Design principles: SOLID, coupling and cohesion

> Track: **Core** · Time: ~20 min · Prerequisites: [2.1 Clean code and refactoring](../01-clean-code-and-refactoring/README.md)
>
> You will be able to: judge a design by its coupling and cohesion, apply the five SOLID principles where they help, use dependency inversion to keep business logic independent of frameworks and databases, and recognise when a principle is being overapplied.

## Why this matters

A design is good if the changes you actually make are cheap. When adding a payment provider means editing the order code, the email code and three tests that mock the database, the design is coupled in the wrong places. Principles such as SOLID are not rules to satisfy; they are names for the patterns that keep changes local.

## The essentials

### Coupling and cohesion

**Cohesion**: how closely the things inside a module belong together. High cohesion means a module has one reason to change. **Coupling**: how much one module depends on the internals of another. Low coupling means you can change one without touching the other. Every principle below is a way to raise cohesion or lower coupling.

Coupling comes in grades, from worst to most acceptable: sharing internal data structures or a database table; depending on another module's concrete class; depending on an interface; depending only on a message or event format.

### SOLID in one table

| Principle | In one sentence | Smell when broken |
| --- | --- | --- |
| **S**ingle responsibility | A module should have one reason to change (one actor who asks for changes) | A class edited by both the billing and the shipping teams |
| **O**pen/closed | Add behaviour by adding code, not by editing working code | A growing `if provider == ...` chain |
| **L**iskov substitution | A subtype must work wherever its parent is expected | A subclass that throws "not supported" for a parent method |
| **I**nterface segregation | Clients should not depend on methods they do not use | A 20-method interface that every fake must implement |
| **D**ependency inversion | Business logic depends on abstractions it owns; details implement them | Domain code that imports the ORM or an HTTP client |

### Dependency inversion in a service

```mermaid
flowchart LR
  subgraph CORE["Domain and use cases: no framework imports"]
    UC[PlaceOrder use case]:::service
    PORT1[[PaymentGateway interface]]:::service
    PORT2[[OrderRepository interface]]:::service
    UC -->|"calls"| PORT1
    UC -->|"calls"| PORT2
  end
  subgraph EDGE["Adapters: frameworks and vendors"]
    HTTP[HTTP controller]:::client
    STRIPE[StripeGateway]:::infra
    PG[PostgresOrderRepository]:::data
    FAKE[In-memory fakes for tests]:::note
  end
  HTTP -->|"invokes"| UC
  STRIPE -.->|"implements"| PORT1
  PG -.->|"implements"| PORT2
  FAKE -.->|"implements"| PORT1
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Arrows into the core point inwards: the use case owns the interfaces, and Stripe, PostgreSQL and the test fakes plug into them.*

This is the heart of hexagonal ("ports and adapters") and clean architecture ([7.2](../../07-architecture/02-architecture-styles/README.md)). It pays off where change is likely: payment providers, storage, external APIs. Tests of the use case run in milliseconds against fakes.

### Other principles that earn their keep

- **DRY (don't repeat yourself)** is about knowledge, not text: one business rule in one place. Two pieces of code that look alike but change for different reasons are not duplication; merging them couples them.
- **YAGNI (you aren't gonna need it)**: do not build the plugin system before the second plugin exists.
- **Composition over inheritance**: assemble behaviour from small objects instead of deep class trees.
- **Law of Demeter**: talk to your direct collaborators, not to `order.customer.address.country.vat_rate`.
- **Tell, don't ask**: ask an object to do the work (`order.cancel()`) rather than pulling its data out and deciding for it.

## In practice

Open/closed and dependency inversion together: adding a provider is a new class, not an edit.

```typescript
// The domain owns this interface
export interface PaymentGateway {
  charge(orderId: string, amountCents: number, idempotencyKey: string): Promise<ChargeResult>;
}

export class PlaceOrder {
  constructor(private payments: PaymentGateway, private orders: OrderRepository) {}

  async run(cmd: PlaceOrderCommand): Promise<Order> {
    const order = Order.create(cmd);                       // domain rules live in Order
    const result = await this.payments.charge(order.id, order.totalCents, cmd.requestId);
    order.markPaid(result.chargeId);
    await this.orders.save(order);
    return order;
  }
}

// Wiring happens once, at the edge (composition root)
const placeOrder = new PlaceOrder(new StripeGateway(config.stripe), new PgOrderRepository(pool));
```

## Production checklist

- [ ] Business rules do not import web frameworks, ORMs or vendor SDKs directly.
- [ ] External providers sit behind interfaces the domain owns.
- [ ] Objects are wired in one composition root, not created deep inside logic.
- [ ] Interfaces are small and shaped by the caller's needs.
- [ ] Each module has a one-line statement of its responsibility.

## Common mistakes

- **An interface for everything.** One implementation and no test need means the interface only adds indirection. Introduce it when a second implementation or a test needs it.
- **DRY across bounded contexts.** Sharing one `Customer` class between billing and support couples teams that change for different reasons.
- **Inheritance for code reuse.** A base class that half its children override is a Liskov violation waiting to happen.
- **Principles as a score.** The test is whether likely changes stay local, not how many principles a design ticks.

## Summary

- Good design keeps likely changes local: high cohesion, low coupling.
- SOLID names five ways to get there; dependency inversion matters most in services.
- Let the domain own interfaces; adapters for frameworks, databases and vendors implement them.
- DRY means one place per business rule, not no similar-looking lines.
- YAGNI and composition over inheritance keep designs small.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Robert C. Martin, *Clean Architecture* (Prentice Hall, 2017). SOLID and the dependency rule.
- John Ousterhout, *A Philosophy of Software Design*, 2nd edition (Yaknyam Press, 2021). A useful counterweight: deep modules over many shallow ones.
- Andrew Hunt and David Thomas, *The Pragmatic Programmer*, 20th anniversary edition (Addison-Wesley, 2019). DRY, orthogonality and tracer bullets.

### Watch

- Sandi Metz, "SOLID Object-Oriented Design" (GoRuCo 2009).
- Kevlin Henney, "SOLID Deconstruction" (ACCU 2016), a critical look at what each principle really says.

### Reference

- Alistair Cockburn, [Hexagonal architecture](https://alistair.cockburn.us/hexagonal-architecture/) (2005).
- Martin Fowler, [Inversion of Control Containers and the Dependency Injection pattern](https://martinfowler.com/articles/injection.html).

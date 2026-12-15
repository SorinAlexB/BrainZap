# 7.4 Domain-driven design

> Track: **Core** · Time: ~20 min · Prerequisites: [7.3 Monolith first, and finding service boundaries](../03-monolith-first-and-service-boundaries/README.md)
>
> You will be able to: use the strategic tools of domain-driven design (ubiquitous language, subdomains, bounded contexts, context maps) to find module and service boundaries, run a short event storming session, and apply the tactical patterns (entities, value objects, aggregates, domain events) where the domain is complex.

## Why this matters

Most painful systems are not slow; they are confusing. The same word means three things in three places, one giant `Customer` class serves sales, billing and support, and every change breaks something unrelated. Domain-driven design (DDD) is a set of tools for modelling the business on purpose and drawing boundaries where the language changes. Those boundaries are the best candidates for modules and services.

## The essentials

### Strategic design: where the boundaries go

- **Ubiquitous language.** Developers and domain experts use the same words, and the code uses them too. If the business says "an order is fulfilled", there is a `fulfil()` method, not `updateStatus(3)`.
- **Subdomains.** Split the business into areas: the **core** subdomain is what makes you different (worth your best people and custom code), **supporting** subdomains are necessary but specific to you, **generic** subdomains are solved problems (auth, billing, email) where you should buy or reuse.
- **Bounded context.** A boundary inside which a model and its language are consistent. "Product" in the catalogue context (description, images, categories) is a different model from "product" in the warehouse context (weight, bin location, stock). Each context owns its model and its data.
- **Context map.** How contexts relate: who depends on whom, and how models are translated at the border.

```mermaid
flowchart LR
  subgraph Core["Core subdomain"]
    Pricing[Pricing and quotes context]:::service
  end
  subgraph Supporting["Supporting subdomains"]
    Catalog[Catalogue context]:::service
    Orders[Ordering context]:::service
    Fulfil[Fulfilment context]:::service
  end
  subgraph Generic["Generic subdomains (buy or reuse)"]
    Identity[Identity provider]:::infra
    Billing[Billing provider]:::infra
  end
  Catalog -->|"published language:<br/>ProductListed events"| Orders
  Pricing -->|"open host service:<br/>quote API"| Orders
  Orders -->|"OrderPlaced event<br/>(customer/supplier)"| Fulfil
  Orders -->|"anti-corruption layer<br/>translates vendor model"| Billing
  Identity -->|"conformist:<br/>we accept their user model"| Orders
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*Each box has its own model; the labels on the arrows say how the models are translated where contexts meet.*

The common relationship patterns: **customer/supplier** (downstream needs shape the upstream plan), **conformist** (downstream simply accepts the upstream model), **anti-corruption layer** (downstream translates a foreign model so it does not leak in), **open host service** and **published language** (upstream offers a stable, documented protocol for many consumers), **shared kernel** (a small shared model two teams change together, used sparingly).

### Finding contexts with event storming

Alberto Brandolini's event storming is a workshop: domain experts and engineers put orange sticky notes for **domain events** ("Quote accepted", "Order placed", "Payment failed") on a long timeline, then add commands, actors, policies ("when payment fails, notify the customer") and hot spots (open questions). Where the language shifts, or the same word changes meaning, a context boundary is likely. Two hours with the right people beats two weeks of guessing. Remote teams use a shared whiteboard.

### Tactical design: modelling inside a context

Use these where the logic is genuinely complex; a CRUD context does not need them.

- **Entity**: has an identity that persists while its attributes change (an `Order` with an id).
- **Value object**: defined only by its values and immutable (`Money(12.50, "EUR")`, `Address`). Most domain concepts should be value objects.
- **Aggregate**: a cluster of objects changed together through one root, which enforces the invariants. One transaction changes one aggregate. Other aggregates are referenced by id.
- **Domain event**: a fact the domain cares about, named in the past tense (`OrderPlaced`). Events connect aggregates and contexts.
- **Repository**: loads and saves whole aggregates.
- **Domain service**: logic that does not belong to one entity (a pricing policy across products).

Design aggregates small. A rule of thumb from Vaughn Vernon: model true invariants in consistency boundaries, keep aggregates small, reference others by id, and use eventual consistency between them.

## In practice

An aggregate that protects its invariants (TypeScript):

```ts
type Money = { readonly amount: number; readonly currency: "EUR" | "USD" };

class Order {
  private lines: { sku: string; qty: number; price: Money }[] = [];
  private status: "draft" | "placed" = "draft";
  private events: { type: "OrderPlaced"; orderId: string; total: Money }[] = [];

  constructor(readonly id: string, readonly customerId: string, readonly currency: Money["currency"]) {}

  addLine(sku: string, qty: number, price: Money) {
    if (this.status !== "draft") throw new Error("Cannot change a placed order");
    if (qty <= 0) throw new Error("Quantity must be positive");
    if (price.currency !== this.currency) throw new Error("Currency mismatch");
    this.lines.push({ sku, qty, price });
  }

  place() {
    if (this.lines.length === 0) throw new Error("Order has no lines");
    this.status = "placed";
    const amount = this.lines.reduce((s, l) => s + l.qty * l.price.amount, 0);
    this.events.push({ type: "OrderPlaced", orderId: this.id, total: { amount, currency: this.currency } });
  }

  pullEvents() { const e = this.events; this.events = []; return e; }
}
```

The repository saves the order and its pulled events in one transaction, and the outbox publishes them ([7.7](../07-data-consistency-across-services/README.md)).

## Production checklist

- [ ] A glossary of the ubiquitous language exists and the code uses its terms.
- [ ] Subdomains are classified as core, supporting or generic, and investment matches.
- [ ] Bounded contexts and their relationships are drawn in a context map.
- [ ] Foreign models (vendors, legacy systems) enter only through an anti-corruption layer.
- [ ] Aggregates are small, enforce their invariants, and one transaction changes one aggregate.

## Common mistakes

- **One model for everything.** A single `Customer` table and class for sales, billing and support couples all three.
- **Tactical patterns everywhere.** Aggregates and repositories for a settings page are ceremony. Spend modelling effort on the core subdomain.
- **Huge aggregates.** Loading a customer with all orders to add one line causes lock contention and slow writes.
- **Letting the vendor model leak.** Stripe or Salesforce field names spread through your domain and lock you in.
- **DDD without domain experts.** Modelling from guesses gives you the developers' vocabulary, not the business's.

## Summary

- Ubiquitous language, subdomains and bounded contexts tell you where boundaries go.
- Context maps describe how models meet; anti-corruption layers keep foreign models out.
- Event storming is the fastest way to find contexts with domain experts.
- Entities, value objects, aggregates and domain events model complex logic; use them where it pays.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Eric Evans, *Domain-Driven Design: Tackling Complexity in the Heart of Software* (Addison-Wesley, 2003).
- Vlad Khononov, *Learning Domain-Driven Design* (O'Reilly, 2021). The most practical modern introduction.
- Vaughn Vernon, *Domain-Driven Design Distilled* (Addison-Wesley, 2016). A short overview.
- Alberto Brandolini, *Introducing EventStorming* (Leanpub).
- Martin Fowler, [BoundedContext](https://martinfowler.com/bliki/BoundedContext.html).

### Watch

- Eric Evans, [DDD and Microservices: At Last, Some Boundaries!](https://www.infoq.com/presentations/ddd-microservices-2016) (QCon London 2016, InfoQ).

### Reference

- [DDD Crew](https://github.com/ddd-crew): free templates for context maps, bounded context canvases and event storming.

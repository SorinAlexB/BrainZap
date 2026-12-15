# 3.3 gRPC, GraphQL and webhooks

> Track: **Core** · Time: ~20 min · Prerequisites: [3.2 HTTP API design](../02-http-api-design/README.md)
>
> You will be able to: choose between REST, gRPC, GraphQL and webhooks for a given client, evolve a Protocol Buffers schema safely, and deliver webhooks reliably and securely.

## Why this matters

REST over JSON is the default, but it is not the best fit for every client. Internal services exchanging thousands of small messages per second benefit from gRPC's binary encoding and generated clients. A mobile app assembling one screen from six resources may want GraphQL. A partner who needs to know when an order ships wants a webhook, not a polling loop. Choosing well, and knowing each style's operational traps, avoids expensive rewrites.

## The essentials

### Picking a style

| Style | Best for | Strengths | Costs |
| --- | --- | --- | --- |
| REST + JSON | Public APIs, browsers, simple CRUD | Universal tooling, HTTP caching, easy to debug with curl | Over- or under-fetching, schema optional |
| gRPC + Protobuf | Internal service-to-service calls | Typed contract, generated clients, compact binary, streaming, deadlines | Needs HTTP/2; browsers need a proxy (gRPC-Web); harder to inspect by hand |
| GraphQL | Client-driven UIs aggregating many resources | Client asks for exactly the fields it needs; one typed schema | Caching is harder; expensive queries; N+1 resolver problem; authorisation per field |
| Webhooks | Notifying external systems of events | Push instead of polling | Delivery, retries, ordering and security are your problem |

A common shape: REST (or GraphQL) at the edge for external clients, gRPC between internal services, webhooks and events for notifications.

### gRPC and Protocol Buffers

You define messages and services in a `.proto` file; code generators produce clients and servers in many languages.

```protobuf
syntax = "proto3";
package orders.v1;

service OrderService {
  rpc GetOrder(GetOrderRequest) returns (Order);
  rpc WatchOrders(WatchOrdersRequest) returns (stream OrderEvent); // server streaming
}

message Order {
  string id = 1;
  int64 total_cents = 2;
  OrderStatus status = 3;
  // field 4 was removed; never reuse its number
  reserved 4;
}
```

Schema evolution rules: field **numbers** identify fields on the wire, so never change or reuse a number; add new fields with new numbers; mark removed ones `reserved`. Old readers ignore unknown fields, so adding is safe.

gRPC has **deadlines**: the client says how long it will wait, and the deadline propagates to downstream calls so work stops when nobody is waiting anymore. Always set one.

One operational trap: gRPC keeps long-lived HTTP/2 connections, so a plain layer-4 load balancer pins each client to one backend and load becomes uneven. Use layer-7 (request-level) load balancing, a service mesh, or client-side balancing (chapter 1.3).

### GraphQL

The server publishes a typed schema; clients send queries naming exactly the fields they want, and the server resolves them field by field. Production concerns:

- **N+1 queries**: resolving `orders { customer { name } }` naively runs one query per order. Batch with a DataLoader-style utility.
- **Cost limits**: a deeply nested query can be enormous. Limit depth and complexity, and consider persisted (allow-listed) queries for your own clients.
- **Caching**: everything goes through one POST endpoint, so HTTP caching does not help by default; persisted queries over GET restore it.
- **Authorisation** must be enforced in resolvers or the business layer, not only at the endpoint.

### Webhooks

```mermaid
sequenceDiagram
  autonumber
  participant App as Your service
  participant Q as Delivery queue
  participant W as Webhook worker
  participant C as Customer endpoint
  App->>Q: Enqueue event (id, type, payload) after commit
  Q->>W: Deliver job
  W->>W: Sign body + timestamp with HMAC secret
  W->>C: POST with signature header, 10 s timeout
  alt 2xx
    C-->>W: 200 OK
    W->>Q: Ack, record success in delivery log
  else timeout or 5xx
    C-->>W: 503
    W->>Q: Retry later with exponential backoff
  end
  Note over W,C: Block private and metadata IPs (SSRF), and receivers dedupe on event id

```

*Webhooks leave through a queue, are signed, retried with backoff and logged, so customers can verify, deduplicate and replay them.*

You POST an event to a URL the customer registered. Make delivery reliable and safe:

- **Sign every request**: an HMAC of the body (and a timestamp) with a per-customer secret, in a header. Receivers verify it and reject old timestamps to stop replays.
- **Retry with backoff** for hours or days on failure; show customers a delivery log and let them replay.
- **At-least-once**: retries mean duplicates. Include a unique event ID so receivers can deduplicate.
- **No ordering guarantee**: include a timestamp or version so receivers can ignore stale events.
- **Thin payloads** are an option: send the event type and ID, and let receivers fetch current state from the API.
- **Protect yourself**: deliver from a queue (chapter 3.5), with timeouts, and block delivery to internal addresses (server-side request forgery, chapter 6.1).

## Production checklist

- [ ] The API style for each consumer is chosen deliberately and written down.
- [ ] Protobuf field numbers are never reused; removed fields are `reserved`; breaking changes are checked in CI (for example with `buf breaking`).
- [ ] Every gRPC call sets a deadline.
- [ ] gRPC traffic is load-balanced per request, not per connection.
- [ ] GraphQL has depth and complexity limits, batching for N+1, and authorisation in the business layer.
- [ ] Webhooks are signed, retried with backoff, carry unique event IDs, and are sent from a queue.

## Common mistakes

- **Reusing a protobuf field number.** Old clients decode new data as the wrong field, silently.
- **gRPC without deadlines.** Requests pile up long after callers gave up.
- **GraphQL without cost limits.** One crafted query takes down the database.
- **Synchronous webhook delivery in the request path.** A slow customer endpoint slows your API.
- **Unsigned webhooks.** Anyone who learns the URL can forge events.

## Summary

- REST for public and browser APIs, gRPC for internal calls, GraphQL for client-driven aggregation, webhooks for push notifications.
- Protobuf evolves by adding fields with new numbers; never reuse numbers.
- gRPC needs deadlines and request-level load balancing.
- GraphQL needs batching, cost limits and authorisation in the business layer.
- Webhooks are at-least-once and unordered: sign them, retry them, give each event an ID.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Marc-André Giroux, *Production Ready GraphQL* (self-published, 2020). The operational side of GraphQL from a GitHub and Shopify API engineer.
- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd ed. (O'Reilly, 2026), the chapter on encoding and evolution.
- Standard Webhooks, [specification](https://www.standardwebhooks.com/): a community specification for signing and delivering webhooks consistently.

### Watch

- Hussein Nasser, [YouTube channel](https://www.youtube.com/@hnasr): detailed comparisons of REST, gRPC, GraphQL and WebSockets.

### Reference

- [gRPC documentation](https://grpc.io/docs/), especially "Core concepts" and "Deadlines".
- [Protocol Buffers: Language Guide (proto 3)](https://protobuf.dev/programming-guides/proto3/) and [Updating a message type](https://protobuf.dev/programming-guides/proto3/#updating).
- [GraphQL: Learn](https://graphql.org/learn/) and the [GraphQL specification](https://spec.graphql.org/).
- [Buf documentation](https://buf.build/docs/) for linting and breaking-change detection of protobuf schemas.

# Exercises: 3.3 gRPC, GraphQL and webhooks

1. **Easy: pick a style.** For each consumer, choose REST, gRPC, GraphQL or webhooks and justify it in two sentences: a public partner API, the checkout service calling the pricing service, a mobile home screen, an accounting system that needs to know when orders are paid.
2. **Medium: a gRPC endpoint.** Define `OrderService.GetOrder` in a `.proto` file, generate code, and implement it beside the REST API. Call it with `grpcurl` with a 100 ms deadline and make the server respect it.
3. **Medium: breaking-change check.** Put the proto under `buf` and run `buf breaking` against the previous commit. Remove a field without reserving it and watch it fail; then do it correctly.
4. **Hard: reliable webhooks.** Add webhooks for `order.paid`: store events in a table, deliver from a worker with exponential backoff, sign with HMAC-SHA256 over `timestamp.body`, and include an event ID. Write a receiver that verifies the signature, rejects events older than 5 minutes and deduplicates by ID.

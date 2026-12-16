# 3.2 HTTP API design

> Track: **Core** · Time: ~20 min · Prerequisites: [1.1 How the web works](../../01-foundations/01-how-the-web-works/README.md), [3.1 Anatomy of a production service](../01-anatomy-of-a-production-service/README.md)
>
> You will be able to: model resources, choose methods and status codes correctly, return useful errors, paginate large collections, version an API, and make writes safe to retry with idempotency keys.

## Why this matters

An API is a promise you cannot easily take back: once clients depend on a field, removing it breaks them. Small decisions have long tails. Offset pagination that worked at 10,000 rows times out at 10 million. A `POST /payments` that is not safe to retry charges a customer twice when a mobile client times out and tries again. Good API design is mostly about predictability and safe retries.

## The essentials

### Resources and methods

Model nouns (resources) and use HTTP methods for verbs:

| Method | Meaning | Safe | Idempotent | Example |
| --- | --- | --- | --- | --- |
| GET | Read | yes | yes | `GET /orders/123` |
| POST | Create, or run a non-idempotent action | no | no | `POST /orders` |
| PUT | Replace the whole resource at this URL | no | yes | `PUT /orders/123` |
| PATCH | Partial update | no | not by definition | `PATCH /orders/123` |
| DELETE | Remove | no | yes | `DELETE /orders/123` |

**Safe** means no intended side effects. **Idempotent** means doing it twice has the same effect as doing it once. Idempotency is what makes retries safe, and retries are unavoidable on networks.

### Status codes that matter

| Code | Use it when |
| --- | --- |
| 200 OK / 201 Created / 204 No Content | Success; 201 with a `Location` header for a new resource |
| 400 Bad Request / 422 Unprocessable Content | Malformed request / well-formed but invalid |
| 401 Unauthorized | Not authenticated (missing or bad credentials) |
| 403 Forbidden | Authenticated, but not allowed |
| 404 Not Found | No such resource (also used to hide existence from unauthorised callers) |
| 409 Conflict | State conflict, for example a version mismatch or a duplicate |
| 429 Too Many Requests | Rate limited; include `Retry-After` |
| 500 / 502 / 503 / 504 | Server fault / bad upstream / unavailable or overloaded / upstream timeout |

Clients retry 5xx and 429 (with backoff), never 4xx except 409 and 429 in specific flows. Returning 200 with `{"error": ...}` breaks every client, proxy and monitor that relies on codes.

### Errors

Use one error shape everywhere. RFC 9457 (Problem Details for HTTP APIs, 2023) defines a standard one:

```json
{
  "type": "https://api.example.com/problems/insufficient-stock",
  "title": "Not enough stock",
  "status": 409,
  "detail": "Only 2 units of SKU-42 are available.",
  "instance": "/orders/req-7f3a"
}
```

### Pagination

**Offset** pagination (`?offset=100000&limit=50`) is simple but the database still scans and discards the skipped rows, and pages shift when rows are inserted. **Cursor** (keyset) pagination returns an opaque cursor that encodes the last seen sort key; the next query is `WHERE (created_at, id) < (:last_created, :last_id) ORDER BY created_at DESC, id DESC LIMIT 50`, which uses an index and stays fast at any depth. Prefer cursors for large or growing collections.

### Idempotency keys

For non-idempotent operations such as creating a payment, let the client send a unique `Idempotency-Key` header. The server stores the key with the result of the first request; a retry with the same key returns the stored result instead of acting again.

```mermaid
sequenceDiagram
  participant C as Client
  participant A as API
  participant DB as Database
  C->>A: POST /payments (Idempotency-Key: k1)
  A->>DB: insert key k1 (unique) + create payment, one transaction
  A--xC: response lost (timeout)
  C->>A: retry POST /payments (Idempotency-Key: k1)
  A->>DB: key k1 exists
  A-->>C: same 201 response as the first time
```

Details that matter: store the key and the effect in the same transaction; reject a reused key with a different request body; expire keys after a period (Stripe keeps them for 24 hours).

### Versioning and evolution

Additive changes (new optional fields, new endpoints) are backward compatible; clients must ignore unknown fields. Removing or renaming fields, changing types or meaning, or adding required inputs are breaking. For breaking changes, publish a new version (`/v2/...` in the path is the most common and the easiest to route), run both, and announce deprecation with dates (the `Deprecation` and `Sunset` headers exist for this).

### Concurrency control

Two clients editing the same order can overwrite each other. Return an `ETag` (a version) on GET and require `If-Match` on updates; respond 412 Precondition Failed if the version changed.

### Describe it

Write the contract in OpenAPI. Generate documentation, client SDKs and request validation from it, and lint it in CI for breaking changes.

## Production checklist

- [ ] Resources are nouns; methods and status codes follow RFC 9110.
- [ ] One error format (RFC 9457 problem details) everywhere.
- [ ] Large collections use cursor pagination with a maximum page size.
- [ ] Every non-idempotent create accepts an idempotency key.
- [ ] Updates use ETag and If-Match, or another version check.
- [ ] The API is described in OpenAPI and checked for breaking changes in CI.
- [ ] Rate limits return 429 with Retry-After.

## Common mistakes

- **200 for errors.** Monitors, caches and clients all misbehave.
- **Retrying non-idempotent POSTs without keys.** Duplicate orders and double charges.
- **Offset pagination on huge tables.** Deep pages get slower and slower.
- **Breaking changes without a version.** Renaming a field breaks every mobile client that has not updated.
- **Leaking internals.** Database column names and stack traces in responses.

## Summary

- Nouns for resources, methods for verbs; GET, PUT and DELETE are idempotent, POST is not.
- Status codes are part of the contract: 4xx is the client's fault, 5xx the server's, 429 means slow down.
- Use RFC 9457 problem details for errors and cursor pagination for large collections.
- Idempotency keys make non-idempotent writes safe to retry.
- Only additive changes are safe; version for breaking ones and announce deprecation.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- JJ Geewax, *API Design Patterns* (Manning, 2021). Systematic, opinionated, based on Google's API design experience.
- Google, [API Improvement Proposals (AIPs)](https://google.aip.dev/), and Microsoft, [REST API Guidelines](https://github.com/microsoft/api-guidelines): two large companies' public rulebooks. Zalando's [RESTful API Guidelines](https://opensource.zalando.com/restful-api-guidelines/) are another excellent example.
- Brandur Leach, [Designing robust and predictable APIs with idempotency](https://stripe.com/blog/idempotency) (Stripe, 2017), and Stripe's [idempotent requests documentation](https://docs.stripe.com/api/idempotent_requests).
- Markus Winand, [We need tool support for keyset pagination](https://use-the-index-luke.com/no-offset): why offset pagination does not scale.

### Watch

- ByteByteGo, [YouTube channel](https://www.youtube.com/@ByteByteGo): short animated explainers on API styles, pagination and idempotency.

### Reference

- RFC 9110 [HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110) (methods, status codes, conditional requests).
- RFC 9457 [Problem Details for HTTP APIs](https://www.rfc-editor.org/rfc/rfc9457).
- [OpenAPI Specification](https://spec.openapis.org/oas/latest.html).

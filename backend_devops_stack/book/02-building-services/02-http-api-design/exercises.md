# Exercises: 2.2 HTTP API design

1. **Easy: status codes.** List every response of the orders API (create, get, list, cancel) with its status code, including validation errors, not found, conflicts and rate limiting. Fix any 200-with-error you find.
2. **Medium: idempotency keys.** Add `Idempotency-Key` support to `POST /orders`: a unique key table written in the same transaction as the order, the stored response replayed on retry, and 422 if the same key comes with a different body. Prove it with a script that sends the same request 10 times concurrently.
3. **Medium: cursor pagination.** Insert 2 million orders. Time `GET /orders` with offset pagination at page 1 and page 30,000. Replace it with keyset pagination on `(created_at, id)` and time again.
4. **Hard: contract in CI.** Describe the API in OpenAPI. Add a CI step that fails when a change is breaking (tools such as `oasdiff` can compare two versions). Make a breaking change and watch it fail.

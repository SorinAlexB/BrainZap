# Exercises: 5.2 API contracts and typed clients

1. **Easy: write the contract.** Describe `POST /orders`, `GET /orders/{id}` and `GET /orders` of the orders service in OpenAPI 3.1, including problem+json errors.
2. **Medium: generate both sides.** Generate TypeScript types and a client with openapi-typescript and openapi-fetch, and add request validation on the server from the same file. Rename a field and watch the frontend fail to compile.
3. **Medium: guard in CI.** Add an oasdiff step that fails on breaking changes. Make one additive and one breaking change on branches and check the results.
4. **Hard: a BFF.** Add a small BFF route that renders the order detail screen from three backend calls (order, customer, shipments), keeps the access token server-side, and returns one screen-shaped response. Measure page load before and after.

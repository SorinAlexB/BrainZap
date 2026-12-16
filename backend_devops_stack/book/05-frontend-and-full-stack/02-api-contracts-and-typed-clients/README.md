# 5.2 API contracts and typed clients

> Track: **Core** · Time: ~15 min · Prerequisites: [3.2 HTTP API design](../../03-backend-services/02-http-api-design/README.md), [5.1 Frontend essentials for backend engineers](../01-frontend-essentials/README.md)
>
> You will be able to: describe an API once in OpenAPI (or a shared schema), generate typed clients and server validation from it, catch breaking changes in CI, and decide when a backend for frontend is worth adding.

## Why this matters

The most common full-stack bug is a disagreement: the backend renamed `total` to `totalCents`, the frontend still reads `total`, and the page shows `undefined` in production. A contract that both sides are generated from, and a CI check that refuses breaking changes, turns that class of bugs into compile errors.

## The essentials

### Contract-first or code-first

| Approach | How | Fits |
| --- | --- | --- |
| Contract-first | Write the OpenAPI document, generate server stubs and clients | Public or multi-team APIs; review the API before code exists |
| Code-first | Annotate server code (FastAPI, NestJS, Spring with springdoc), export OpenAPI | One team owns both ends; fast iteration |
| Shared types in one repo | Zod or TypeScript types used by both server and client (tRPC, ts-rest) | A TypeScript monorepo with one frontend |

Any of these works if there is **one source of truth** that both sides are checked against in CI.

### From one contract to both sides

```mermaid
flowchart LR
  C[(openapi.yaml: the contract)]:::data --> G1[Generate server validation and types]:::service
  C --> G2[Generate typed client and TanStack Query hooks]:::client
  C --> D[Docs and mock server]:::note
  C --> CI{"CI: diff against main"}:::infra
  CI -->|"additive change"| OK[Merge]:::service
  CI -->|"breaking: removed field,<br/>new required param"| FAIL[Block, or bump the major version]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Server checks, client types, docs and mocks all come from one file, and CI compares that file with main to catch breaking changes before release.*

### Breaking and non-breaking changes

Safe (additive): a new endpoint, a new optional request field, a new response field, a new enum value **if clients were told to tolerate unknown values**. Breaking: removing or renaming a field, making an optional field required, changing a type or a status code, tightening validation. Tools such as oasdiff or openapi-diff classify changes automatically. Clients should ignore unknown fields (the tolerant reader); servers should never remove a field without a deprecation period.

### Validate at the edge, on both sides

The server validates every request against the schema and rejects with 400 or 422 problem+json. The client can validate responses in development (Zod) to catch drift early. Generate types; do not hand-write them.

### Backend for frontend (BFF)

A BFF is a thin server owned by the frontend team that sits between one UI and the backend services. It aggregates several calls into one, shapes data for the screen, keeps tokens out of the browser (the session cookie stays on the BFF), and lets the UI evolve without changing shared APIs. Add one when a UI needs many calls per screen or different clients (web, mobile) need different shapes. Do not put business rules in it. Frameworks with server functions (Next.js route handlers and server actions, Remix loaders) often play this role.

### Forms and uploads end to end

Share the validation schema between the form and the endpoint; map server-side errors back to fields; send uploads to object storage with presigned URLs ([3.6](../../03-backend-services/06-files-and-object-storage/README.md)) and post only the key to the API.

## In practice

Generate a typed client and fail CI on breaking changes:

```bash
# Typed client for TypeScript from the contract
npx openapi-typescript api/openapi.yaml -o web/src/api/schema.d.ts

# In CI: compare the contract on this branch with main
docker run --rm -v "$PWD":/w tufin/oasdiff breaking \
  /w/main-openapi.yaml /w/api/openapi.yaml --fail-on ERR
```

```typescript
import createClient from "openapi-fetch";
import type { paths } from "./api/schema";

const api = createClient<paths>({ baseUrl: "/api" });
const { data, error } = await api.GET("/orders/{id}", { params: { path: { id } } });
// data is typed from the contract; a renamed field is a compile error here
```

## Production checklist

- [ ] One contract (OpenAPI or shared schema) is the source of truth, versioned with the code.
- [ ] Server request validation and client types are generated from it.
- [ ] CI blocks breaking contract changes unless the major version changes.
- [ ] Clients ignore unknown fields and handle unknown enum values.
- [ ] Deprecated fields carry a removal date and are monitored for use before removal.
- [ ] A BFF, if any, holds no business rules and keeps tokens server-side.

## Common mistakes

- **Hand-written client types** that drift from the server.
- **Renaming a field in place.** Add the new one, deprecate the old one, remove later.
- **Strict clients that crash on a new enum value.** Plan for unknown values.
- **A BFF that grows business logic.** It becomes a second backend with no owner.

## Summary

- One contract, generated into server validation, client types, docs and mocks.
- Know which changes break clients; let CI enforce it.
- Validate at the edges; be a tolerant reader.
- Use a BFF to shape data per UI and keep tokens out of the browser, not to hold business rules.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Arnaud Lauret, *The Design of Web APIs* (Manning, 2019).
- Sam Newman, [Backends for Frontends pattern](https://samnewman.io/patterns/architectural/bff/).
- Zalando, [RESTful API Guidelines](https://opensource.zalando.com/restful-api-guidelines/), especially compatibility rules.

### Watch

- Phil Sturgeon's articles and talks on API design-first workflows at [apisyouwonthate.com](https://apisyouwonthate.com/).

### Reference

- [OpenAPI Specification](https://spec.openapis.org/oas/latest.html).
- [openapi-typescript](https://openapi-ts.dev/), [oasdiff](https://github.com/oasdiff/oasdiff), [Zod](https://zod.dev/).

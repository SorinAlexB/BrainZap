# 6.4 Threat modelling and secure design

> Track: **Core** · Time: ~20 min · Prerequisites: [6.1 Secure development and the OWASP Top 10](../01-application-security/README.md)
>
> You will be able to: run a one-hour threat model on a feature using the four questions and STRIDE, draw the data-flow diagram it needs, turn threats into security requirements and tests, and apply the secure design patterns that remove whole classes of threats.

## Why this matters

Most security bugs are cheap to fix in a design review and expensive to fix after an incident. "Insecure design" is its own category in the OWASP Top 10 because scanners cannot find a missing authorisation rule or an abusable business flow; only people thinking about the design can. Threat modelling is that thinking, done briefly and regularly, not a 60-page document written once.

## The essentials

### Four questions

The Threat Modeling Manifesto reduces the practice to four questions:

1. **What are we working on?** A data-flow diagram of the feature.
2. **What can go wrong?** Threats, found with a structure such as STRIDE.
3. **What are we going to do about it?** Mitigate, eliminate, transfer or accept each threat.
4. **Did we do a good enough job?** Review, test the mitigations, revisit when the design changes.

### Draw the data flow, mark the boundaries

```mermaid
flowchart LR
  subgraph INTERNET["Untrusted: internet"]
    U[Customer browser]:::client
    PSP[Payment provider webhooks]:::client
  end
  subgraph EDGE["DMZ"]
    GW[API gateway: TLS, rate limit, auth]:::infra
  end
  subgraph CORE["Trusted: service network"]
    API[Orders API]:::service
    Q[(Queue)]:::data
    W[Refund worker]:::service
    DB[(Orders DB: PII, payment refs)]:::data
  end
  U -->|"1. POST /refunds (session cookie)"| GW
  PSP -->|"2. refund.succeeded webhook (signed)"| GW
  GW -->|"3. forwards with user id"| API
  API -->|"4. insert refund request"| DB
  API -->|"5. enqueue"| Q
  Q -->|"6. consume"| W
  W -->|"7. call provider API (secret key)"| PSP
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*Every numbered flow that crosses a trust boundary is a place to ask the STRIDE questions; the refund flow has three such crossings.*

### STRIDE: what can go wrong at each crossing

| Threat | Violates | Example in the refund flow | Typical mitigation |
| --- | --- | --- | --- |
| **S**poofing | Authentication | Forged webhook claims a refund succeeded | Verify the provider's signature and timestamp |
| **T**ampering | Integrity | User changes the refund amount in the request | Compute the amount server-side from the order |
| **R**epudiation | Non-repudiation | Support agent denies issuing a refund | Audit log with actor, time and reason |
| **I**nformation disclosure | Confidentiality | Refund endpoint returns another user's order | Object-level authorisation check on every id |
| **D**enial of service | Availability | Thousands of refund requests flood the worker | Rate limits, queue limits, idempotency |
| **E**levation of privilege | Authorisation | Customer calls the agent-only "force refund" | Role checks in the service, not only the UI |

Add **abuse cases** for business logic: refunding twice in parallel, refunding after the item was resold, using refunds to launder stolen cards. LINDDUN does the same for privacy threats; for AI features add prompt injection and data exfiltration ([8.4](../../08-system-design/04-ai-features-in-backend-services/README.md)).

### From threats to requirements and tests

Write each accepted mitigation as a requirement with an owner and a test: "Webhook handler rejects requests with an invalid signature or a timestamp older than 5 minutes; test: replayed and forged webhooks return 401." Put them in the backlog with the feature, not in a separate security document. OWASP ASVS gives a ready list of verifiable requirements to choose from.

### Secure design patterns

Some designs remove threats instead of mitigating them:

- **Secure defaults**: deny by default, private buckets, authorisation required unless explicitly public.
- **Least privilege** for every service, job and person ([6.5](../05-secrets-and-identity/README.md)).
- **Compute, don't trust**: derive prices, amounts and roles on the server.
- **Idempotency keys** for anything that moves money.
- **Separation of duties** for dangerous actions (a second approver above a threshold).
- **Centralised, tested authorisation** (one policy layer, not checks scattered in handlers).
- **Minimise data**: data you do not store cannot leak.

### Keep it light

Threat-model a feature when it adds a trust boundary, handles money or personal data, or adds an external integration. One hour, three to six people (developer, product, someone from security or a security champion), a whiteboard and the four questions. Revisit when the design changes.

## In practice

A threat model record that fits in the pull request or design doc:

```markdown
## Threat model: refunds (2026-12-15)
Scope: flows 1-7 in the diagram. Assets: payment references, customer PII, money.
| # | Flow | STRIDE | Threat | Decision | Requirement / test | Owner |
|---|------|--------|--------|----------|--------------------|-------|
| 1 | 2 | S | Forged webhook marks refund paid | Mitigate | Verify HMAC + 5-min timestamp window; test forged and replayed | Ana |
| 2 | 1 | T | Client sets refund amount | Eliminate | Amount derived from order lines; request has no amount field | Ben |
| 3 | 1 | E | Customer calls agent-only force refund | Mitigate | Policy check `refund:force` in service; test as customer gets 403 | Ana |
| 4 | 1 | D | Parallel refund requests refund twice | Mitigate | Unique (order_id) on active refund + idempotency key | Ben |
| 5 | 7 | I | Provider secret key leaks from worker logs | Mitigate | Key from secrets manager; log scrubber test | Chen |
Accepted risks: none. Review again when partial refunds are added.
```

## Production checklist

- [ ] Features that add trust boundaries, money, personal data or integrations get a threat model before build.
- [ ] Each threat model has a data-flow diagram with trust boundaries.
- [ ] Every mitigation is a backlog item with an owner and a test.
- [ ] Accepted risks are written down with who accepted them.
- [ ] Threat models are revisited when the design changes.

## Common mistakes

- **The 60-page threat model.** Written once, read never. Keep it to a table next to the design.
- **Only external attackers.** Insiders, compromised dependencies and misbehaving partners are threats too.
- **Threats without decisions.** A list of risks with no owner changes nothing.
- **UI-only authorisation.** Hiding a button is not a control; the service must check.
- **Doing it after launch.** The cheapest moment is the design review.

## Summary

- Four questions: what are we building, what can go wrong, what will we do, did we do enough.
- Draw the data flow, mark trust boundaries, and apply STRIDE (and abuse cases) at each crossing.
- Turn each threat into a requirement with an owner and a test.
- Prefer designs that eliminate threats: secure defaults, least privilege, server-side computation, idempotency.
- Keep it short, regular and part of normal design work.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Adam Shostack, *Threat Modeling: Designing for Security* (Wiley, 2014), and *Threats: What Every Engineer Should Learn from Star Wars* (Wiley, 2023).
- Izar Tarandach and Matthew J. Coles, *Threat Modeling: A Practical Guide for Development Teams* (O'Reilly, 2020).
- [Threat Modeling Manifesto](https://www.threatmodelingmanifesto.org/) (2020).

### Watch

- Adam Shostack's talks on the four-question framework (search his name on YouTube; for example his OWASP and RSA Conference sessions).

### Reference

- OWASP, [Threat Modeling Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Threat_Modeling_Cheat_Sheet.html) and [Application Security Verification Standard (ASVS)](https://owasp.org/www-project-application-security-verification-standard/).
- [OWASP Threat Dragon](https://owasp.org/www-project-threat-dragon/) for diagrams; [LINDDUN](https://linddun.org/) for privacy threats.

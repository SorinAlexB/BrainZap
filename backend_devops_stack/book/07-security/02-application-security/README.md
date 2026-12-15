# 7.2 Application security and the OWASP Top 10

> Track: **Core** · Time: ~40 min · Prerequisites: [7.1 Authentication and authorization](../01-authentication-and-authorization/README.md)
>
> You will be able to: name the OWASP Top 10:2025 risks and how each shows up in a backend, prevent injection and server-side request forgery, configure security headers and CORS correctly, and run a lightweight threat model.

## Why this matters

Most breaches do not need clever attackers. They use a predictable list of mistakes: an endpoint without an ownership check, a string concatenated into SQL, a URL fetcher that can reach the cloud metadata service, a debug page left on in production, an error message that leaks a stack trace. The OWASP Top 10 is that list, built from data on real applications. Knowing it by heart is part of the job.

## The essentials

### The OWASP Top 10:2025

Published in November 2025. Categories, with what they look like in a backend:

| # | Risk | Backend example | Main defence |
| --- | --- | --- | --- |
| A01 | Broken Access Control (now includes SSRF) | `GET /orders/124` returns another user's order; a URL fetcher reaches internal services | Deny by default, object-level checks, egress allow-lists |
| A02 | Security Misconfiguration | Default credentials, debug mode on, open storage bucket, verbose errors | Hardened, reviewed, automated configuration |
| A03 | Software Supply Chain Failures | A compromised or vulnerable dependency or build step | Pinned, scanned, signed dependencies and builds (chapter 7.3) |
| A04 | Cryptographic Failures | Plain HTTP, weak hashing, secrets in plain text | TLS everywhere, vetted libraries, managed keys |
| A05 | Injection | SQL built by string concatenation; shell commands from user input | Parameterised queries, no shell, output encoding |
| A06 | Insecure Design | No rate limit on password reset; business logic abuse | Threat modelling, abuse cases in design |
| A07 | Authentication Failures | Credential stuffing, weak session handling | Chapter 7.1: MFA, rate limits, proper sessions |
| A08 | Software or Data Integrity Failures | Unsigned updates, unsafe deserialisation of untrusted data | Signatures, safe formats, integrity checks |
| A09 | Security Logging and Alerting Failures | A breach goes unnoticed for months | Log security events, alert on them (chapter 13.1) |
| A10 | Mishandling of Exceptional Conditions | Errors that fail open, leak details, or leave state half-changed | Fail closed, generic error messages, transactional cleanup |

### Injection

Never build queries or commands by concatenating input. Use parameters:

```python
# Vulnerable: input becomes SQL
cur.execute(f"SELECT * FROM orders WHERE customer_email = '{email}'")
# Safe: input is sent as a value, never parsed as SQL
cur.execute("SELECT * FROM orders WHERE customer_email = %s", (email,))
```

ORMs parameterise for you, until someone uses a raw query or builds an `ORDER BY` from user input; allow-list identifiers such as sort columns. The same rule applies to shell commands (pass argument arrays, no shell), LDAP, XPath, and template engines.

### Validate input, encode output

Validate at the boundary against a schema: types, lengths, ranges, formats, allowed values. Reject rather than "clean". Encode output for its context (HTML, JSON, SQL, shell); in APIs, always return `Content-Type: application/json` so browsers do not interpret responses as HTML. Limit request body sizes.

### Server-side request forgery (SSRF)

Any feature that fetches a URL the user supplies (webhooks, image import, link previews, PDF rendering) can be pointed at internal addresses: `http://169.254.169.254/` (cloud instance metadata, which can hand out credentials), `http://localhost:6379`, internal admin services. Defences: allow-list destinations where possible; otherwise resolve the hostname and block private, loopback and link-local ranges at connection time (to defeat DNS rebinding), disable redirects or re-check each hop, and run fetchers in a network segment without access to internal services. On AWS, require IMDSv2, which needs a session token that a simple forged GET cannot obtain.

### Browser-facing headers

| Header | Purpose |
| --- | --- |
| `Strict-Transport-Security` | Browsers use HTTPS only for this host |
| `Content-Security-Policy` | Restricts where scripts and other resources load from; the main defence in depth against XSS |
| `X-Content-Type-Options: nosniff` | No MIME sniffing |
| `frame-ancestors` in CSP (or `X-Frame-Options`) | Prevents clickjacking |

**CORS** (cross-origin resource sharing) is a browser mechanism that relaxes the same-origin policy for listed origins. It is not an access control mechanism for your API: non-browser clients ignore it. Never reflect any `Origin` back together with `Access-Control-Allow-Credentials: true`.

### Errors and logging

Return generic error messages to clients and log the details server-side with a request ID. Never return stack traces, SQL errors or internal hostnames. Log security-relevant events (logins, failures, permission denials, admin actions) without logging secrets or personal data you do not need.

### Rate limiting and abuse

Login, password reset, signup, search and any expensive endpoint need rate limits per user, per IP and globally. Business logic needs abuse cases: what if someone applies the same coupon 1,000 times in parallel?

### Threat modelling in 30 minutes

For each new feature, draw the data flow, mark trust boundaries (internet to API, API to database, API to third party), and ask the four questions of the Threat Modeling Manifesto: What are we working on? What can go wrong? What are we going to do about it? Did we do a good enough job? STRIDE (spoofing, tampering, repudiation, information disclosure, denial of service, elevation of privilege) is a handy prompt for the second question.

### Automate the checks

SAST (static analysis, for example Semgrep or CodeQL) and dependency scanning in CI; DAST (dynamic scanning, for example OWASP ZAP) against a staging environment; a periodic penetration test for important systems.

## Production checklist

- [ ] Every query is parameterised; dynamic identifiers are allow-listed.
- [ ] Input is validated against schemas at the boundary; body sizes are limited.
- [ ] URL-fetching features have SSRF protection; IMDSv2 (or equivalent) is enforced.
- [ ] Security headers are set at the edge; CORS allows only known origins.
- [ ] Errors to clients are generic; details are logged with request IDs.
- [ ] Security events are logged and alerted on.
- [ ] Sensitive endpoints are rate-limited.
- [ ] SAST and dependency scanning run in CI; DAST runs against staging.
- [ ] New features get a short threat model.

## Common mistakes

- **Trusting the client.** Prices, roles and user IDs sent from the frontend must be checked or derived on the server.
- **Raw SQL "just this once".** Especially sort and filter parameters.
- **Fetching arbitrary URLs from servers.** SSRF to the metadata endpoint is a known route to cloud credential theft.
- **CORS as security.** It only instructs browsers.
- **Fail-open error handling.** An exception in the authorization check that defaults to "allow".

## Summary

- The OWASP Top 10:2025 starts with broken access control (now including SSRF), misconfiguration and supply chain failures.
- Parameterise every query; validate input against schemas; encode output for its context.
- Treat any server-side URL fetch as an SSRF risk: allow-list, block internal ranges, isolate.
- Use security headers at the edge; CORS is not access control.
- Fail closed, keep error details in logs, rate-limit sensitive endpoints, and threat-model new features.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Andrew Hoffman, *Web Application Security*, 2nd ed. (O'Reilly, 2024). Attack and defence, explained for engineers.
- Adam Shostack, *Threats: What Every Engineer Should Learn from Star Wars* (Wiley, 2023), and the [Threat Modeling Manifesto](https://www.threatmodelingmanifesto.org/).
- PortSwigger, [Web Security Academy](https://portswigger.net/web-security): free, hands-on labs for every vulnerability class here. The best way to learn by attacking.

### Watch

- OWASP, [YouTube channel](https://www.youtube.com/@OWASPGLOBAL): AppSec conference talks, including sessions on the Top 10.

### Reference

- [OWASP Top 10:2025](https://owasp.org/Top10/2025/).
- [OWASP Cheat Sheet Series](https://cheatsheetseries.owasp.org/), especially SQL Injection Prevention, SSRF Prevention, Input Validation, and HTTP Headers.
- [OWASP Application Security Verification Standard (ASVS)](https://owasp.org/www-project-application-security-verification-standard/): a detailed checklist for reviews.
- MDN, [Cross-Origin Resource Sharing (CORS)](https://developer.mozilla.org/en-US/docs/Web/HTTP/CORS) and [Content Security Policy](https://developer.mozilla.org/en-US/docs/Web/HTTP/CSP).

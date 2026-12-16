# 6.3 Browser-facing security: cookies, CORS, CSRF, CSP

> Track: **Core** · Time: ~20 min · Prerequisites: [6.2 Authentication and authorization](../02-authentication-and-authorization/README.md)
>
> You will be able to: set session cookies that resist theft and cross-site use, configure CORS without opening your API, prevent CSRF, stop XSS with output encoding and a strict Content Security Policy, and ship the security headers every site needs.

## Why this matters

A backend that is secure against direct attacks can still be abused through its users' browsers. A cookie readable by JavaScript is stolen by one XSS bug; a permissive CORS rule lets any website read a logged-in user's data; a missing CSRF defence lets another site transfer money in the user's name. These are configuration and habit, not cryptography, and they are where full-stack apps most often go wrong.

## The essentials

### The same-origin policy and what crosses it

An **origin** is scheme + host + port (`https://app.example.com:443`). By default, a page can *send* requests to other origins (forms, images, scripts) but cannot *read* their responses. Most browser attacks either abuse the sending (CSRF) or get code into your origin (XSS), which then reads everything.

```mermaid
flowchart TB
  subgraph EVIL["evil.example (attacker's page)"]
    E1[Auto-submitting form to your API]:::risk
    E2[fetch with credentials to your API]:::risk
  end
  subgraph APP["app.example (your origin)"]
    PAGE[Your page]:::client
    XSS[Injected script via unescaped input]:::risk
  end
  API[Your API at api.example]:::service
  E1 -->|"sends cookie? blocked by SameSite=Lax/Strict<br/>and CSRF token check"| API
  E2 -->|"can it read the response? only if CORS allows evil.example"| API
  XSS -->|"runs as your origin: blocked by output encoding<br/>and a strict CSP"| PAGE
  PAGE -->|"legitimate request with cookie"| API
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Three doors: other sites sending requests with your cookies (CSRF), other sites reading responses (CORS), and attacker script running inside your origin (XSS). Each has its own lock.*

### Session cookies done right

```http
Set-Cookie: __Host-session=9f2c...; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=28800
```

- `HttpOnly`: JavaScript cannot read it, so XSS cannot steal it.
- `Secure`: sent only over HTTPS.
- `SameSite=Lax` (or `Strict`): not sent on cross-site sub-requests and form POSTs, which blocks most CSRF.
- The `__Host-` prefix: the browser enforces `Secure`, `Path=/` and no `Domain`, so a sibling subdomain cannot set or overwrite it.
- Rotate the session id at login and on privilege change; expire it server-side.

Storing access tokens in `localStorage` makes them readable by any script on the page; a session cookie (often held by a BFF, [5.2](../../05-frontend-and-full-stack/02-api-contracts-and-typed-clients/README.md)) is safer for browser apps.

### CSRF

Cross-site request forgery makes a logged-in user's browser send a state-changing request. Defences, layered: `SameSite` cookies; a CSRF token (synchroniser token or signed double-submit cookie) on every state-changing request; checking the `Origin` header (or `Sec-Fetch-Site`) on unsafe methods; and never changing state on `GET`. APIs that only accept bearer tokens in an `Authorization` header are not exposed to CSRF, because browsers do not add that header automatically.

### CORS

CORS lets *you* allow specific other origins to read responses. Configure an explicit allow list of origins; allow credentials only for those; never reflect the request's `Origin` blindly; never combine `*` with credentials (browsers refuse it, and reflection works around that dangerously). CORS does not protect the API from curl or servers: authentication and authorisation do.

### XSS and Content Security Policy

Cross-site scripting gets attacker-controlled script into your page. Primary defence: **contextual output encoding**, which modern frameworks (React, Angular, Vue, server templates) do by default. Danger zones are the escape hatches: `dangerouslySetInnerHTML`, `v-html`, `innerHTML`, `| safe`, URLs in `href` (block `javascript:`), and rendering Markdown. Sanitise user HTML with a maintained library (DOMPurify).

Defence in depth: a strict **Content Security Policy** with nonces, so only scripts your server marked can run:

```http
Content-Security-Policy: default-src 'self'; script-src 'nonce-r4nd0m' 'strict-dynamic'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'
```

Roll out with `Content-Security-Policy-Report-Only` first and collect violation reports.

### Headers every site should send

`Strict-Transport-Security: max-age=31536000; includeSubDomains`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, `frame-ancestors` in CSP against clickjacking, and a `Permissions-Policy` that disables features you do not use.

## In practice

Express middleware for CORS and CSRF origin checks (the same logic applies in any framework):

```typescript
const ALLOWED = new Set(["https://app.example.com"]);

app.use((req, res, next) => {
  const origin = req.get("Origin");
  if (origin && ALLOWED.has(origin)) {
    res.set({ "Access-Control-Allow-Origin": origin, "Access-Control-Allow-Credentials": "true", Vary: "Origin" });
  }
  if (req.method === "OPTIONS") return res.sendStatus(204);
  const unsafe = !["GET", "HEAD", "OPTIONS"].includes(req.method);
  if (unsafe && (!origin || !ALLOWED.has(origin)) && req.get("Sec-Fetch-Site") !== "same-origin") {
    return res.status(403).json({ type: "about:blank", title: "Cross-site request blocked" });
  }
  next();
});
```

## Production checklist

- [ ] Session cookies are `Secure`, `HttpOnly`, `SameSite=Lax` or `Strict`, with the `__Host-` prefix.
- [ ] No access or refresh tokens in `localStorage`.
- [ ] State-changing requests require a CSRF token or a verified `Origin`; `GET` never changes state.
- [ ] CORS uses an explicit origin allow list, with `Vary: Origin`.
- [ ] No unsanitised HTML rendering; framework escape hatches are reviewed.
- [ ] A nonce-based CSP is enforced (after a report-only period); HSTS, nosniff, Referrer-Policy and frame-ancestors are set.

## Common mistakes

- **Reflecting any `Origin` with credentials.** Any website can read your logged-in users' data.
- **Tokens in `localStorage`.** One XSS bug exfiltrates every session.
- **`SameSite=None` because something broke.** Find out why instead; it turns CSRF protection off.
- **A CSP with `'unsafe-inline'` scripts.** It no longer stops injected inline script.
- **Believing CORS protects the API.** It only controls what browsers let pages read.

## Summary

- The same-origin policy blocks reading, not sending: CSRF abuses sending, XSS runs inside your origin.
- Cookies: `Secure`, `HttpOnly`, `SameSite`, `__Host-`; keep tokens out of JavaScript's reach.
- CSRF: SameSite plus tokens or Origin checks; no state changes on GET.
- CORS: explicit allow list; it is not access control.
- XSS: encoding by default, sanitise HTML, enforce a strict CSP.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- OWASP Cheat Sheets: [Cross-Site Request Forgery Prevention](https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html), [Cross Site Scripting Prevention](https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html), [Content Security Policy](https://cheatsheetseries.owasp.org/cheatsheets/Content_Security_Policy_Cheat_Sheet.html).
- Google, [Strict CSP](https://csp.withgoogle.com/docs/strict-csp.html).
- Andrew Hoffman, *Web Application Security*, 2nd edition (O'Reilly, 2024).

### Watch

- PortSwigger Web Security Academy, [learning paths with free labs](https://portswigger.net/web-security) for CSRF, CORS and XSS.

### Reference

- MDN, [Set-Cookie](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Set-Cookie), [CORS](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CORS), [CSP](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CSP).
- [securityheaders.com](https://securityheaders.com/) and Mozilla's [HTTP Observatory](https://developer.mozilla.org/en-US/observatory) to check a site's headers.

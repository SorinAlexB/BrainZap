# 3.1 Authentication and authorization

> Track: **Core** · Time: ~45 min · Prerequisites: [2.2 HTTP API design](../../02-building-services/02-http-api-design/README.md)
>
> You will be able to: store passwords safely, choose between server-side sessions and tokens, explain the OAuth 2.0 authorization code flow with PKCE and what OpenID Connect adds, validate a JWT correctly, and enforce authorization on every object.

## Why this matters

Broken access control has been the number one risk in the OWASP Top 10 since 2021, and it still is in the 2025 edition. The typical bug is mundane: `GET /orders/123` checks that the caller is logged in but not that order 123 is theirs. Meanwhile, homegrown login systems store passwords badly, accept unsigned tokens, or never expire sessions. Authentication answers "who are you?"; authorization answers "may you do this, to this object?". Both must be right on every request.

## The essentials

### Passwords

If you store passwords at all, store only a slow, salted hash: Argon2id is the current first choice, with scrypt or bcrypt as alternatives (OWASP Password Storage Cheat Sheet). Never a fast hash such as SHA-256, never encryption. Add rate limiting and lockout or back-off on login, check new passwords against known-breached lists, and offer multi-factor authentication (passkeys, which are WebAuthn credentials, are the strongest widely available option). Often the best choice is not to store passwords: delegate login to an identity provider.

### Sessions or tokens

| | Server-side session | Self-contained token (JWT) |
| --- | --- | --- |
| What the client holds | An opaque random ID in a cookie | A signed token with claims (user, expiry, scopes) |
| Validation | Look up the session store | Verify the signature and claims locally |
| Revocation | Delete the session: immediate | Hard until expiry; keep access tokens short-lived |
| Best for | Browser apps talking to their own backend | APIs, service-to-service, third-party clients |

For browser sessions, set cookies `HttpOnly` (JavaScript cannot read them), `Secure` (HTTPS only) and `SameSite=Lax` or `Strict` (limits cross-site request forgery). Rotate the session ID at login.

### OAuth 2.0 and OpenID Connect

**OAuth 2.0** (RFC 6749) is a framework for delegated authorization: a client application gets an **access token** to call an API on a user's behalf, without seeing their password. **OpenID Connect** (OIDC) is an identity layer on top: it adds an **ID token** that tells the client who logged in. Use OIDC for "log in with ...", and OAuth access tokens for calling APIs.

The flow to use for web, mobile and single-page apps is the **authorization code flow with PKCE**:

```mermaid
sequenceDiagram
  participant U as User's browser
  participant C as Client app
  participant AS as Authorization server
  participant API as Resource server (API)
  C->>U: redirect to AS with code_challenge
  U->>AS: login, consent
  AS->>U: redirect back with authorization code
  U->>C: code
  C->>AS: code + code_verifier
  AS-->>C: access token (+ ID token, refresh token)
  C->>API: request with Authorization: Bearer token
  API->>API: validate token, check scopes and ownership
```

PKCE (RFC 7636) binds the code to the client that started the flow, so an intercepted code is useless. The implicit flow and the password grant are deprecated by the OAuth 2.0 Security Best Current Practice (RFC 9700, 2025) and omitted from the OAuth 2.1 draft (still an Internet-Draft as of December 2026). For machine-to-machine calls, use the **client credentials** grant.

### Validating a JWT

A JWT has a header, a payload of claims, and a signature. Validate on every request:

1. The signature, with a key you trust (fetched from the issuer's JWKS endpoint), and an **allow-listed algorithm**. Reject `alg: none` and never let the token choose the algorithm.
2. `iss` (issuer) is the one you expect, `aud` (audience) is your API, `exp` has not passed, `nbf` is reached.
3. Then the scopes or roles your endpoint requires.

JWT payloads are encoded, not encrypted: never put secrets in them. Keep access tokens short-lived (minutes) and use refresh tokens, stored securely and rotated, for longer sessions.

### Authorization models

- **RBAC** (role-based): permissions attach to roles (admin, support, customer). Simple, coarse.
- **ABAC** (attribute-based): rules over attributes of user, resource and context ("support can read orders in their region during their shift").
- **ReBAC** (relationship-based): permissions follow relationships ("can edit a document if editor of its folder"), as in Google's Zanzibar paper; open-source implementations include OpenFGA and SpiceDB.

Whatever the model, enforce it in one place in the backend, on **every** request and for **every object**, with deny by default. Hiding a button in the UI is not authorization.

### Service-to-service identity

Internal calls need identity too: mTLS with workload certificates (SPIFFE is a standard for workload identity), or OAuth client credentials. "It is on the internal network" is not authentication.

## Production checklist

- [ ] Passwords (if stored) use Argon2id, scrypt or bcrypt with OWASP-recommended parameters; login is rate-limited; MFA is available.
- [ ] Session cookies are HttpOnly, Secure and SameSite; session IDs rotate on login.
- [ ] OAuth clients use the authorization code flow with PKCE; no implicit or password grants.
- [ ] JWT validation checks signature with an allow-listed algorithm, issuer, audience and expiry.
- [ ] Access tokens are short-lived; refresh tokens rotate and can be revoked.
- [ ] Every endpoint checks object-level authorization, deny by default, in one shared layer.
- [ ] Internal service calls are authenticated.
- [ ] Tests cover "user A cannot access user B's data".

## Common mistakes

- **Checking authentication but not ownership.** The IDOR (insecure direct object reference) bug: change the ID in the URL and read someone else's data.
- **Trusting the JWT header's algorithm.** Allow-list algorithms in your validator.
- **Long-lived bearer tokens.** A leaked token works for weeks.
- **Storing tokens in localStorage in browser apps.** Any XSS can read them; prefer HttpOnly cookies with a backend-for-frontend.
- **Rolling your own crypto or OAuth server.** Use a maintained library or identity provider.

## Summary

- Authentication is who you are; authorization is what you may do to which object, checked on every request.
- Hash passwords with Argon2id, scrypt or bcrypt, or delegate login to an identity provider.
- Use OAuth 2.0 authorization code with PKCE; OIDC adds the ID token for login.
- Validate JWTs fully: signature with allow-listed algorithm, iss, aud, exp; keep them short-lived.
- Enforce object-level authorization centrally, deny by default, and test it.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Justin Richer and Antonio Sanso, *OAuth 2 in Action* (Manning, 2017). The clearest book-length explanation of OAuth.
- Aaron Parecki, [OAuth 2.0 Simplified](https://www.oauth.com/), free online, by an editor of the OAuth 2.1 draft.
- Ruoming Pang et al., "Zanzibar: Google's Consistent, Global Authorization System", USENIX ATC 2019, [paper](https://www.usenix.org/conference/atc19/presentation/pang).
- Andrew Hoffman, *Web Application Security*, 2nd ed. (O'Reilly, 2024).

### Watch

- Nate Barbettini, [OAuth and OpenID Connect in Plain English](https://gotopia.tech/sessions/1276/oauth-and-openid-connect-in-plain-english) (GOTO). The most-recommended one-hour introduction to both protocols; also on the GOTO Conferences YouTube channel.

### Reference

- OWASP Cheat Sheets: [Authentication](https://cheatsheetseries.owasp.org/cheatsheets/Authentication_Cheat_Sheet.html), [Password Storage](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html), [Session Management](https://cheatsheetseries.owasp.org/cheatsheets/Session_Management_Cheat_Sheet.html), [Authorization](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html).
- RFC 6749 [OAuth 2.0](https://www.rfc-editor.org/rfc/rfc6749), RFC 7636 [PKCE](https://www.rfc-editor.org/rfc/rfc7636), RFC 9700 [OAuth 2.0 Security Best Current Practice](https://www.rfc-editor.org/rfc/rfc9700), RFC 7519 [JWT](https://www.rfc-editor.org/rfc/rfc7519), RFC 8725 [JWT Best Current Practices](https://www.rfc-editor.org/rfc/rfc8725).
- [OpenID Connect Core 1.0](https://openid.net/specs/openid-connect-core-1_0.html).
- [OAuth 2.1 draft](https://datatracker.ietf.org/doc/draft-ietf-oauth-v2-1/) (status as of December 2026: Internet-Draft).

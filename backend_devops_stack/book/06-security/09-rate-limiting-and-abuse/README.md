# 6.9 Rate limiting and abuse prevention

> Track: **Core** · Time: ~15 min · Prerequisites: [3.2 HTTP API design](../../03-backend-services/02-http-api-design/README.md), [3.4 Caching](../../03-backend-services/04-caching/README.md)
>
> You will be able to: choose a rate-limiting algorithm and the key to limit on, place limits at the edge and in the service, return correct 429 responses, and defend login, signup and business flows against credential stuffing, scraping and bots.

## Why this matters

Every public endpoint will be called far more than you planned: by a client with a retry bug, a scraper, a credential-stuffing botnet trying leaked passwords, or a competitor buying up limited stock. Without limits, one actor degrades the service for everyone, runs up your cloud and SMS bills, and turns business rules (one coupon per customer) into suggestions.

## The essentials

### Algorithms

| Algorithm | How | Trade-off |
| --- | --- | --- |
| Fixed window | Count per key per minute; reset at the boundary | Simple; allows 2x bursts at window edges |
| Sliding window (log or counter) | Count over the last N seconds | Smooth; more memory (log) or approximate (counter) |
| Token bucket | Tokens refill at rate r up to capacity b; each request takes one | Allows bursts up to b, steady rate r; the common default |
| Leaky bucket / queue | Requests drain at a fixed rate | Smooths output; adds latency |
| Concurrency limit | At most N requests in flight per key | Protects slow, expensive endpoints |

### Where limits live

```mermaid
flowchart LR
  C[Clients and bots]:::client -->|"all traffic"| EDGE[CDN / WAF: per-IP limits, bot detection, challenges]:::infra
  EDGE -->|"allowed"| GW[API gateway: per API key and per user limits]:::infra
  GW -->|"allowed"| SVC[Service: per-account business limits, concurrency limits]:::service
  SVC -->|"check and increment, atomic"| R[(Redis: counters and buckets)]:::data
  EDGE -.->|"429 or challenge"| C
  GW -.->|"429 + Retry-After"| C
  SVC -.->|"429, or 409 for business rules"| C
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*Cheap, coarse limits stop floods at the edge; precise per-user and business limits live where the identity and the rules are known.*

### Choosing the key

Limit on what the attacker cannot cheaply change: **authenticated account or API key** first, then **IP or IP range** for anonymous traffic (careful with carrier-grade NAT and corporate proxies, which put many users behind one IP), and **global** limits for expensive resources (SMS sends per hour across all users). Combine them: a login attempt can be limited per account *and* per IP *and* globally.

### Responding

Return `429 Too Many Requests` with `Retry-After`, and consider the `RateLimit` and `RateLimit-Policy` header fields (an IETF draft, widely used in similar forms) so well-behaved clients can slow down. Clients should back off with jitter. Do not leak whether an account exists through different limit behaviour.

### Abuse beyond request counts

- **Credential stuffing**: attackers try leaked email and password pairs. Defences: per-account and per-IP limits, MFA, checking passwords against known breaches (k-anonymity APIs such as Have I Been Pwned's), alerting on login failure spikes, and bot detection or challenges at the edge.
- **Enumeration**: signup and password reset that reveal which emails exist. Return the same response either way.
- **Expensive actions**: SMS and email sending, exports, search. Cap per account and globally; require verified accounts.
- **Business logic**: coupons, referrals, free trials and limited stock. Enforce rules with atomic database operations and unique constraints ([4.6](../../04-data/06-transactions-and-consistency/README.md)), not with request counting alone.
- **Scraping**: rate limits, pagination caps, and requiring authentication for bulk data.

## In practice

A token bucket in Redis, atomic thanks to a Lua script (the pattern used by many gateway plugins):

```lua
-- KEYS[1] = bucket key, ARGV = capacity, refill_per_sec, now_ms, cost
local cap, rate, now, cost = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3]), tonumber(ARGV[4])
local b = redis.call("HMGET", KEYS[1], "tokens", "ts")
local tokens, ts = tonumber(b[1]) or cap, tonumber(b[2]) or now
tokens = math.min(cap, tokens + (now - ts) / 1000 * rate)
local allowed = tokens >= cost
if allowed then tokens = tokens - cost end
redis.call("HSET", KEYS[1], "tokens", tokens, "ts", now)
redis.call("PEXPIRE", KEYS[1], math.ceil(cap / rate * 1000) + 1000)
return { allowed and 1 or 0, tokens }
```

Call it with a key such as `rl:login:acct:<id>` and `rl:login:ip:<ip>`, and reject if either denies. Decide what happens when Redis is down: usually fail open for ordinary endpoints and fail closed for expensive ones such as SMS.

## Production checklist

- [ ] Every public endpoint has a limit; expensive ones have per-account and global caps.
- [ ] Login, signup and password reset have per-account and per-IP limits and do not reveal whether accounts exist.
- [ ] 429 responses include `Retry-After`; clients back off with jitter.
- [ ] Business rules (coupons, stock, trials) are enforced atomically in the database.
- [ ] Edge protection (WAF, bot detection) is in front of the API.
- [ ] Limit hits and login failure rates are monitored and alerted on.

## Common mistakes

- **Limiting only by IP.** Botnets rotate IPs; a whole office shares one. Limit by account too.
- **Non-atomic counters.** `GET` then `SET` lets bursts through; use atomic increments or scripts.
- **Using rate limits to enforce business rules.** Two parallel requests within the limit still redeem a coupon twice.
- **Different responses for existing and unknown accounts.** An enumeration oracle.
- **No global cap on paid actions.** A bot sends 100,000 SMS on your bill.

## Summary

- Token bucket is the usual default; concurrency limits protect slow endpoints.
- Coarse limits at the edge, precise per-user and business limits in the service.
- Key on account, API key, IP and global together.
- Answer 429 with Retry-After; clients back off.
- Abuse needs more than counting: MFA, breached-password checks, uniform responses and atomic business rules.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Stripe, [Scaling your API with rate limiters](https://stripe.com/blog/rate-limiters) (2017).
- Cloudflare, [How we built rate limiting capable of scaling to millions of domains](https://blog.cloudflare.com/counting-things-a-lot-of-different-things/) (2017).
- OWASP, [Credential Stuffing Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Credential_Stuffing_Prevention_Cheat_Sheet.html) and [OWASP Automated Threats to Web Applications](https://owasp.org/www-project-automated-threats-to-web-applications/).

### Watch

- ByteByteGo, "Design a rate limiter" explainers on the [ByteByteGo YouTube channel](https://www.youtube.com/@ByteByteGo).

### Reference

- IETF draft, [RateLimit header fields for HTTP](https://datatracker.ietf.org/doc/draft-ietf-httpapi-ratelimit-headers/).
- Have I Been Pwned, [Pwned Passwords API (k-anonymity)](https://haveibeenpwned.com/API/v3#PwnedPasswords).

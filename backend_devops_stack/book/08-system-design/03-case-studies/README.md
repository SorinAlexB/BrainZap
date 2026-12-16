# 8.3 Case studies: rate limiter, chat and news feed

> Track: **Deep** · Time: ~20 min · Prerequisites: [8.1 A method for system design](../01-a-method-for-system-design/README.md), [8.2 Scaling reads and writes](../02-scaling-reads-and-writes/README.md)
>
> You will be able to: apply the six-step method to three classic designs, estimate their load, choose data models and algorithms, and explain how each fails and scales.

## Why this matters

These three problems appear constantly in design reviews and interviews because each one stresses a different part of a system: a rate limiter stresses shared state under very high request rates, chat stresses long-lived connections and ordering, and a news feed stresses fan-out and read latency. Working through them with the same method builds the instincts you need for problems nobody has written up.

## The essentials

### Case 1: a distributed rate limiter

**Requirements.** Limit each API key to N requests per window across 50 API instances; add under 2 ms p99; return 429 with `Retry-After`; keep serving if the limiter store is down (fail open for most endpoints, closed for login and payments).

**Estimate.** 50,000 requests per second at peak means 50,000 limiter checks per second: one Redis cluster handles this with room to spare.

**Algorithm.** Token bucket (allows bursts up to capacity, refills at a steady rate) or sliding window counter (approximates a true sliding window with two fixed windows). Both need one atomic read-modify-write per request, so run them as a Redis Lua script or use `INCR` with expiry ([6.9](../../06-security/09-rate-limiting-and-abuse/README.md)).

```mermaid
flowchart LR
  C[Client with API key]:::client -->|"request"| GW[API instance]:::service
  GW -->|"EVALSHA token_bucket(key, rate, burst)"| R[(Redis cluster,<br/>key sharded by API key)]:::data
  R -->|"allowed, remaining=41"| GW
  GW -->|"200 + RateLimit headers"| C
  R -->|"denied, retry in 3 s"| GW
  GW -->|"429 + Retry-After: 3"| C
  GW -.->|"Redis timeout after 2 ms"| FO{"Endpoint policy"}:::risk
  FO -->|"fail open: local limit only"| GW
  FO -->|"fail closed: login, payments"| C
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*One atomic script per request keeps the count exact across instances; a short timeout and a per-endpoint failure policy keep the limiter from becoming the outage.*

**Deep-dive and scale.** Shard keys across the Redis cluster by API key. For very hot keys, pre-check with an in-process token bucket and sync with Redis less often (trading exactness for latency). Multi-region: limit per region with a share of the global quota, or accept approximate global limits.

### Case 2: a chat system

**Requirements.** One-to-one and group chats up to 500 members, delivery in under 500 ms p99 while online, offline delivery and push notifications, message history, read receipts, ordering within a conversation.

**Estimate.** 10 million daily users, 40 messages each: 4 × 10⁸ messages a day, about 5,000 per second average and 25,000 at peak. At 300 bytes each, about 120 GB a day, 44 TB a year before replication: history needs a store that partitions well.

**Design.** Clients hold a WebSocket to a gateway tier ([3.7](../../03-backend-services/07-real-time-websockets-and-sse/README.md)). Sending: the chat service assigns a per-conversation sequence number, writes the message (partition key `conversation_id`, clustering by sequence, for example in Cassandra or ScyllaDB, or PostgreSQL partitioned by conversation for smaller scale), then publishes to the members' gateways via a broker; offline members get a push notification. Clients sync by asking for messages after their last sequence number, which also handles reconnects and multiple devices.

**Deep-dive and failure.** Ordering comes from the sequence per conversation, not timestamps ([7.9](../../07-architecture/09-distributed-systems-failures/README.md)). Clients generate a message id so retries are deduplicated. Large groups fan out on read from the conversation instead of copying the message into every member's inbox. A gateway crash drops its connections; clients reconnect elsewhere and sync by sequence. End-to-end encryption (as in Signal's protocol) moves key management to the clients and limits server-side search.

### Case 3: a news feed

**Requirements.** Home feed of posts from accounts a user follows, ranked or reverse-chronological, first page under 200 ms p99, new posts visible within a minute, some accounts with millions of followers.

**Estimate.** 50 million daily users, each opening the feed 10 times: 5 × 10⁸ feed reads a day, about 6,000 per second average, 30,000 at peak. Posts: 5 million a day, about 60 per second. Reads outnumber writes about 100 to 1, so precompute.

**Design.** Fan-out on write for normal accounts: when a post is created, a worker pushes its id into each follower's feed list (a capped list in Redis or a wide-column row per user). For accounts above a follower threshold, fan-out on read: merge their recent posts at read time. The feed service reads the precomputed ids, merges celebrity posts, ranks, hydrates post content from a cache, and returns a cursor ([8.2](../02-scaling-reads-and-writes/README.md)).

**Deep-dive and failure.** Inactive users do not need precomputed feeds; build theirs on demand. Deletions and blocks are filtered at read time. Ranking is a separate model behind a timeout with a reverse-chronological fallback. Backlogged fan-out workers delay new posts but do not break reads; alert on fan-out lag.

### What to take away

| Problem | Hardest part | Key technique |
| --- | --- | --- |
| Rate limiter | Exact shared counters at high rate and low latency | Atomic scripts, sharding by key, explicit fail-open policy |
| Chat | Ordering and delivery across devices and reconnects | Per-conversation sequence, sync by cursor, store then publish |
| News feed | Fast reads despite huge fan-out | Hybrid fan-out, precomputed lists, ranking with fallback |

## In practice

A token bucket in Redis Lua (atomic per key):

```lua
-- KEYS[1] = bucket key; ARGV = rate (tokens/s), burst, now (ms), cost
local rate, burst, now, cost = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3]), tonumber(ARGV[4])
local b = redis.call("HMGET", KEYS[1], "tokens", "ts")
local tokens = tonumber(b[1]) or burst
local ts = tonumber(b[2]) or now
tokens = math.min(burst, tokens + (now - ts) / 1000 * rate)
local allowed = tokens >= cost
if allowed then tokens = tokens - cost end
redis.call("HSET", KEYS[1], "tokens", tokens, "ts", now)
redis.call("PEXPIRE", KEYS[1], math.ceil(burst / rate * 1000) + 1000)
local retry_ms = allowed and 0 or math.ceil((cost - tokens) / rate * 1000)
return { allowed and 1 or 0, math.floor(tokens), retry_ms }
```

Pass `now` from the caller (or use `redis.call("TIME")`) and test burst, refill and concurrency explicitly.

## Production checklist

- [ ] Each design starts with requirements and numbers, and states which part is hardest.
- [ ] Shared counters and sequences are updated atomically in one place.
- [ ] Ordering comes from sequences or a single leader, never from client timestamps.
- [ ] Hot keys and celebrity accounts have an explicit strategy.
- [ ] Every dependency has a timeout and a stated failure behaviour (fail open, fail closed, degrade).

## Common mistakes

- **Non-atomic read-then-write counters.** Concurrent requests slip past the limit.
- **Ordering chat by timestamps.** Messages from devices with skewed clocks appear out of order.
- **Fan-out on write for everyone.** A celebrity post creates millions of writes and delays all feeds.
- **No fallback for ranking or the limiter.** A helper component takes the whole feature down.
- **Skipping estimates.** The data store choice for 44 TB a year differs from one for 4 GB.

## Summary

- The same six steps work for every problem; each case has one hardest part to deep-dive.
- Rate limiters: atomic token buckets in a shared store, sharded, with a failure policy.
- Chat: gateways for connections, sequence per conversation, store then publish, sync by cursor.
- Feeds: hybrid fan-out, precomputed lists, ranking with a fallback.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Alex Xu, *System Design Interview: An Insider's Guide*, volume 1 (2020): rate limiter, chat system and news feed chapters.
- Stripe, [Scaling your API with rate limiters](https://stripe.com/blog/rate-limiters) (2017).
- Discord, [How Discord stores trillions of messages](https://discord.com/blog/how-discord-stores-trillions-of-messages) (2023).
- The ML/AI book in this repository: [System design case studies](https://github.com/SorinAlexB/BrainZap/tree/main/ml_ai_stack/book/15-system-design/13-system-design-case-studies).

### Watch

- Raffi Krikorian, [Timelines at Scale](https://www.infoq.com/presentations/Twitter-Timeline-Scalability) (QCon San Francisco 2012, InfoQ).

### Reference

- IETF draft, [RateLimit header fields for HTTP](https://datatracker.ietf.org/doc/draft-ietf-httpapi-ratelimit-headers/) (Internet-Draft as of December 2026).

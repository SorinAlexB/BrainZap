# 3.4 Caching

> Track: **Core** · Time: ~20 min · Prerequisites: [4.2 Relational databases in production](../../04-data/02-postgres-in-production/README.md)
>
> You will be able to: choose where to cache (client, CDN, application, database), apply cache-aside correctly, pick TTLs and invalidation strategies, and prevent stampedes and stale-data bugs.

## Why this matters

A cache can cut database load by 90% and latency by an order of magnitude. It also introduces the two classic problems: stale data ("I changed my address and the old one still shows") and new failure modes (the cache restarts, every request hits the database at once, and the database falls over). Most teams add a cache under pressure; this chapter is about adding it deliberately.

## The essentials

### Where to cache

```mermaid
flowchart LR
  U[Browser cache]:::client -->|"miss: request"| CDN[CDN or edge cache]:::infra
  CDN -->|"miss"| LB[Reverse proxy cache]:::infra
  LB -->|"miss"| APP[In-process cache]:::service
  APP -->|"miss"| R[(Shared cache, e.g. Redis)]:::data
  R -->|"miss: query"| DB[(Database and its buffer cache)]:::data
  DB -.->|"write: invalidate or let TTL expire"| R
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*Each layer closer to the user saves more work but is harder to invalidate; public, rarely changing data belongs at the edge, per-user data in the application tier.*

The closer to the user, the bigger the saving and the harder the invalidation. Static assets and public, rarely changing responses belong at the browser and CDN (chapter 1.3). Per-user or fast-changing data belongs in the application tier.

### HTTP caching headers

`Cache-Control: public, max-age=300` lets browsers and CDNs reuse a response for 5 minutes; `private` restricts it to the browser; `no-store` forbids caching (use it for sensitive data). `ETag` plus `If-None-Match` lets clients revalidate cheaply with a 304 Not Modified. Version static asset URLs (`app.3f9a1c.js`) and cache them for a year.

### Application caching patterns

| Pattern | How | Use when |
| --- | --- | --- |
| Cache-aside (lazy loading) | Read: try cache, on miss read DB and fill cache. Write: update DB, then delete the cache key | The default; simple; cache holds only what is read |
| Read-through | The cache library loads from the DB on a miss | Same as cache-aside, logic in one place |
| Write-through | Writes go to cache and DB together | Data read right after it is written |
| Write-behind | Writes go to cache, flushed to DB later | Rarely: risks losing writes |

On writes with cache-aside, **delete** the key rather than setting it. Setting it from two concurrent writers can leave the older value in the cache; deleting lets the next read load the current value. A small race remains (a reader can repopulate a stale value just after the delete), which is one reason every entry also needs a TTL.

### TTLs and invalidation

Every cached entry gets a TTL, even if you also invalidate explicitly: it bounds how long any bug can serve stale data. Pick the TTL from how stale the business can tolerate. Add a little random jitter to TTLs so entries written together do not expire together.

### Stampedes (thundering herd)

When a hot key expires, hundreds of requests miss at once and all query the database. Defences:

- **Request coalescing** (single flight): only one request recomputes; the others wait for its result.
- **Stale-while-revalidate**: serve the old value briefly while one request refreshes it in the background.
- **Jittered TTLs** and **early probabilistic refresh**.

A cold cache after a restart is a fleet-wide stampede: warm it gradually, and make sure the database can survive a cold start, or protect it with limits (chapter 7.8).

### What to measure

Hit ratio, latency, evictions, memory use, and the database load the cache saves. A falling hit ratio is an early warning.

### Redis in one paragraph

Redis is an in-memory data structure server: strings, hashes, lists, sets, sorted sets, streams, with per-key TTLs. It is commonly used for caching, rate limiting, sessions, leaderboards and simple queues. Set `maxmemory` and an eviction policy (`allkeys-lru` for a pure cache). Persistence is optional; for a cache, assume data can vanish. Note the licensing history: Redis moved from BSD to source-available licences in 2024, which led to the Linux Foundation fork Valkey; Redis 8 (2025) added AGPLv3 as an option. Check the current licence terms for your use (as of 2026).

## In practice

Cache-aside with coalescing, in Python-like pseudocode:

```python
def get_product(pid: str) -> dict:
    key = f"product:v1:{pid}"           # version the key format
    if (hit := cache.get(key)) is not None:
        return hit
    with single_flight(key):            # one loader per key per instance
        if (hit := cache.get(key)) is not None:
            return hit
        row = db.fetch_product(pid)
        cache.set(key, row, ttl=300 + random.randint(0, 30))
        return row

def update_product(pid: str, changes: dict) -> None:
    db.update_product(pid, changes)
    cache.delete(f"product:v1:{pid}")   # delete, do not set
```

## Production checklist

- [ ] Each cache has a documented owner, purpose, TTL and tolerated staleness.
- [ ] Every entry has a TTL with jitter.
- [ ] Writes invalidate (delete) affected keys after committing to the database.
- [ ] Hot keys are protected against stampedes (coalescing or stale-while-revalidate).
- [ ] The service still works, slower, if the cache is down; the database can survive a cold cache.
- [ ] Hit ratio, evictions and memory are monitored.
- [ ] Sensitive responses use `Cache-Control: no-store` or `private`.

## Common mistakes

- **Caching without a TTL.** One missed invalidation serves stale data forever.
- **Setting instead of deleting on write.** Concurrent writers leave an old value in the cache.
- **Treating the cache as the database.** Evictions and restarts lose data.
- **A cache that hides a missing index.** It works until the cache is cold.
- **Caching personalised responses publicly.** A CDN serves one user's page to another.

## Summary

- Cache as close to the user as the data allows; HTTP headers control browsers and CDNs.
- Cache-aside is the default: read through the cache, delete the key on write.
- Every entry gets a TTL with jitter; TTL equals tolerated staleness.
- Prevent stampedes with coalescing or stale-while-revalidate; survive a cold cache.
- Measure hit ratio and evictions; the service must work without the cache.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Rajesh Nishtala et al., "Scaling Memcache at Facebook", NSDI 2013, [USENIX](https://www.usenix.org/conference/nsdi13/technical-sessions/presentation/nishtala). Leases against stampedes and stale sets, at enormous scale.
- AWS, [Caching challenges and strategies](https://builder.aws.com/content/3K9TeXp6strMiJ4vhakpRD7BQWO/caching-challenges-and-strategies) (Amazon Builders' Library). Practical failure modes of caches in production.
- Ilya Grigorik, [*High Performance Browser Networking*](https://hpbn.co/), on HTTP caching.

### Watch

- ByteByteGo, [YouTube channel](https://www.youtube.com/@ByteByteGo): short explainers on caching strategies and cache failure modes.

### Reference

- MDN, [HTTP caching](https://developer.mozilla.org/en-US/docs/Web/HTTP/Caching), and RFC 9111 [HTTP Caching](https://www.rfc-editor.org/rfc/rfc9111).
- Redis, [documentation](https://redis.io/docs/latest/), including key eviction.
- [Valkey documentation](https://valkey.io/docs/).

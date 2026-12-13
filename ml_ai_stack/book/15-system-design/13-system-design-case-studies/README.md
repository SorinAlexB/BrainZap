# 15.13 System design case studies

> Track: **Core** · Time: ~80 min · Prerequisites: [15.11 A method for system design](../11-system-design-method/README.md), [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md), [15.6 Partitioning and sharding](../06-partitioning/README.md)
>
> You will be able to: design a URL shortener, a rate limiter, a news feed and a search autocomplete from requirements to bottlenecks, and back each key decision with a number you computed or a simulation you ran.

**Origin.** These four problems are standard warm-ups of system design interviews ([Xu 2020](#references)); Kleppmann's book uses the home timeline as its running example of load ([Kleppmann 2017](#references), ch. 1). The building blocks are older: the token bucket descends from the leaky bucket of 1980s network traffic policing ([Turner 1986](#references)), and the trie (prefix tree) from de la Briandais (1959) and Fredkin (1960), who named it after re*trie*val ([Fredkin 1960](#references)).

## Why this matters

A team ships a model behind an HTTP endpoint. A single client's retry loop sends 5,000 requests a second and every other user times out. Another team builds a "recommended for you" feed that recomputes every timeline on every page load and needs forty database round trips per view. Both failures come from the same gap: not knowing the handful of patterns that every large system reuses. ML systems are ordinary systems with a model inside; the model is rarely the part that falls over first.

## Intuition

Each case study follows the method of [15.11](../11-system-design-method/README.md), restated here in one line per step:

1. **Requirements.** What must it do (functional) and how well (latency, availability, scale: non-functional)?
2. **Estimates.** Requests per second, storage, read/write ratio. Two significant figures are enough.
3. **API and data model.** The calls clients make and what is stored.
4. **High-level design.** Boxes and arrows, one path per request type.
5. **Deep dive.** The one or two parts that are actually hard.
6. **Bottlenecks and trade-offs.** What breaks first at 10× the load, and what you gave up.

The four problems each teach one idea that comes back everywhere:

| Case | Core idea | Where it returns in ML systems |
| --- | --- | --- |
| URL shortener | Read-heavy key-value lookup; ID generation; caching | Feature lookup by entity id, model registry lookups |
| Rate limiter | Counting events in time windows, per key | Protecting model endpoints, per-user quotas on LLM tokens |
| News feed | Precompute at write time versus compute at read time | Batch versus online prediction ([15.14](../14-ml-system-design/README.md)) |
| Autocomplete | Precomputed top-k per prefix | Candidate generation and caching of ranked results |

## The idea, precisely

### Estimates for the URL shortener

Requirements: given a long URL return a short code; given a code, redirect to the long URL. Assume 20 million new links per day, 50 redirects per new link (read/write ratio 50:1), links kept for 10 years, about 500 bytes per record (the long URL, the code, the owner, timestamps).

```text
writes/s  = 20,000,000 / 86,400            ≈ 231
reads/s   = 231 × 50                        ≈ 11,600
records   = 20,000,000 × 365 × 10           = 7.3 × 10¹⁰
storage   = 7.3 × 10¹⁰ × 500 bytes          ≈ 36.5 TB
```

Code length: with 62 symbols (0-9, a-z, A-Z), k characters give 62ᵏ codes. 62⁶ ≈ 5.7 × 10¹⁰ is below 7.3 × 10¹⁰; 62⁷ ≈ 3.5 × 10¹² is 48 times more than needed. Seven characters it is.

### Two ways to mint a code

- **Counter + base62.** A global counter hands out 0, 1, 2, ...; write each number in base 62. Unique by construction; needs a counter service that does not hand out the same number twice (ranges of ids per server, so each server goes to the counter rarely). Codes are guessable: anyone can enumerate links.
- **Hash + truncate.** Take a hash of the URL and keep 7 base62 characters. No coordination, but two URLs can collide. The chance follows the **birthday problem**: n random codes from a space of N are all distinct with probability

```text
P(no collision) = (1 − 1/N)(1 − 2/N)···(1 − (n−1)/N)  ≈  exp(−n(n−1) / (2N))
```

With N = 62⁷ and n = 10⁶ links: n² / 2N ≈ 10¹² / 7.04 × 10¹² ≈ 0.142, so P(collision) ≈ 1 − e^−0.142 ≈ 0.13. Collisions are likely long before the space fills (13% at a million links, near certain at ten million), so a hash-based design must detect them (check the store before inserting) and retry with a salt.

### Rate limiting in windows

A rate limiter answers "may this key (user, IP, API token) make a request now?" Four classic algorithms, for a limit of L requests per window of W seconds:

| Algorithm | State per key | Guarantee | Weakness |
| --- | --- | --- | --- |
| **Fixed window** | one counter | ≤ L per aligned window [kW, (k+1)W) | up to 2L in a short span across a boundary |
| **Sliding window log** | one timestamp per allowed request | ≤ L in every window (t − W, t] | memory grows with L |
| **Sliding window counter** | two counters | approximate; assumes the previous window was evenly spread | can exceed L when traffic is bursty |
| **Token bucket** (capacity C, refill rate r) | tokens and a timestamp | ≤ C + r·T in any interval of length T | allows bursts of C by design |

The token bucket bound is a two-line argument: the bucket holds at most C tokens at the start of any interval, at most r·T more arrive during it, and each allowed request spends one.

### Fan-out for a news feed

A post by a user with f followers can be handled two ways ([Kleppmann 2017](#references), ch. 1):

- **Fan-out on read (pull).** Store the post once. To read a timeline, fetch the recent posts of each of the F accounts you follow and merge them: 1 write per post, F reads per timeline view.
- **Fan-out on write (push).** Copy the post into each follower's precomputed timeline (an inbox): 1 + f writes per post, 1 read per view.

Push wins when reads far outnumber posts, which is usual (Twitter in 2012: about 4.6k posts/s against 300k timeline reads/s). Its worst case is a post by someone with millions of followers. The **hybrid** pushes posts from ordinary accounts and pulls posts from "celebrity" accounts (f above a threshold) at read time.

### Autocomplete with a trie

A **trie** stores strings as paths from a root, one character per edge, so every string with prefix p lives in the subtree below the node for p. Finding that node costs O(|p|). Returning the k most frequent completions by walking the subtree costs time proportional to the subtree's size, which for a one-letter prefix is a large part of the whole trie. The fix is to **cache the top k at every node**, so a lookup is O(|p|) and nothing more.

Keeping the cache exact on updates is easy when counts only increase. Suppose a node's cached list is the true top k and the count of word w goes up. Every word outside the list was beaten by the k listed words; those words' counts did not drop, so they still beat it. The new top k is therefore among the old list plus w: merge, sort, cut to k. (If counts can decrease, as with time decay, the cache must be rebuilt periodically instead.)

## Build it

The code is in [`src/`](src/): [`url_shortener.py`](src/url_shortener.py), [`rate_limiters.py`](src/rate_limiters.py), [`news_feed.py`](src/news_feed.py) and [`autocomplete_trie.py`](src/autocomplete_trie.py).

### Step 1: the URL shortener

```mermaid
flowchart LR
  C[Client] -->|POST /links long_url| API[API servers]
  API --> ID[ID ranges service]
  API --> DB[(Key-value store: code -> url)]
  C -->|GET /code| API
  API --> Cache[(Cache: hot codes)]
  Cache -.miss.-> DB
  API -->|302 Location: long_url| C
```

First the estimates, then base62:

```python
from url_shortener import (CounterShortener, HashShortener, base62_decode,
                           base62_encode, collision_probability, shortener_estimate)

est = shortener_estimate(new_per_day=20e6, read_write_ratio=50, years=10, bytes_per_record=500)
print({k: f"{v:,.0f}" if v > 100 else round(v, 1) for k, v in est.items()})
print(f"62^6 = {62**6:.2e}, 62^7 = {62**7:.2e}")

print(base62_encode(125), base62_encode(62**6), base62_encode(62**7 - 1))
assert all(base62_decode(base62_encode(n)) == n for n in range(10_000))
```

Expected output:

```text
{'writes_per_s': '231', 'reads_per_s': '11,574', 'records': '73,000,000,000', 'storage_tb': 36.5}
62^6 = 5.68e+10, 62^7 = 3.52e+12
21 1000000 ZZZZZZZ
```

125 = 2·62 + 1, so its digits are "2" and "1". Starting the counter at 62⁶ makes every code exactly 7 characters long. Now the two minting strategies, with a deliberately tiny 3-character hash so collisions appear:

```python
counter = CounterShortener(start=62**6)
a = counter.shorten("https://example.com/a-very/long/path?id=1")
b = counter.shorten("https://example.com/another")
print(a, b, counter.shorten("https://example.com/a-very/long/path?id=1") == a)

tiny = HashShortener(length=3)
codes = [tiny.shorten(f"https://example.com/page/{i}") for i in range(5_000)]
assert len(set(codes)) == 5_000
assert all(tiny.resolve(c) == f"https://example.com/page/{i}" for i, c in enumerate(codes))
print("collisions resolved:", tiny.collisions)

for n in [10**5, 10**6, 10**7]:
    print(f"n = {n:>10,}: P(some collision among 7-char codes) = {collision_probability(n, 62**7):.4f}")
```

Expected output:

```text
1000000 1000001 True
collisions resolved: 60
n =    100,000: P(some collision among 7-char codes) = 0.0014
n =  1,000,000: P(some collision among 7-char codes) = 0.1324
n = 10,000,000: P(some collision among 7-char codes) = 1.0000
```

The exact birthday probability for a million links, 0.1324, matches the 0.13 approximation above. Ten million links (half a day of traffic at our scale) make a collision a near certainty, so the collision check is not optional.

Deep-dive decisions that the code does not show:

- **301 or 302.** A 301 (moved permanently) is cached by browsers, so repeat clicks never reach you: less load, no click analytics. A 302 (found, temporary) sends every click through you. Pick 302 if analytics matter.
- **Caching.** Link popularity is heavy-tailed, so a cache holding a small fraction of codes serves most reads. 11,600 reads/s fit on a few servers; the cache is for latency and headroom.
- **Partitioning.** 36.5 TB, about 110 TB with three replicas, is more than one machine should hold; hash-partition by code ([15.6](../06-partitioning/README.md)). Lookups are by exact key, so hash partitioning loses nothing.

### Step 2: rate limiters and the boundary burst

```mermaid
flowchart LR
  C[Client] --> RL{Rate limiter}
  RL -->|allowed| S[Model endpoint]
  RL -->|429 Too Many Requests, Retry-After| C
  RL --- K[(Counters per key, shared store)]
```

The limit is 10 requests per 60 seconds. A client sends 10 requests in the last second of a window and 10 more in the first second of the next:

```python
from rate_limiters import (FixedWindow, SlidingWindowCounter, SlidingWindowLog,
                           TokenBucket, max_in_any_window)

def limiters():
    return {"fixed window": FixedWindow(10, 60), "sliding log": SlidingWindowLog(10, 60),
            "sliding counter": SlidingWindowCounter(10, 60), "token bucket": TokenBucket(10, 10 / 60)}

burst = [59.0 + 0.1 * i for i in range(10)] + [60.0 + 0.1 * i for i in range(10)]
for name, lim in limiters().items():
    allowed = [t for t in burst if lim.allow(t)]
    print(f"{name:>15}: allowed {len(allowed):>2}, most in any 60 s window: {max_in_any_window(allowed, 60)}")
```

Expected output:

```text
   fixed window: allowed 20, most in any 60 s window: 20
    sliding log: allowed 10, most in any 60 s window: 10
sliding counter: allowed 10, most in any 60 s window: 10
   token bucket: allowed 10, most in any 60 s window: 10
```

The fixed window let through 20 requests in two seconds: the window reset at t = 60. Now a long, irregular stream (Poisson arrivals at 0.5 requests per second, three times the allowed rate):

```python
import numpy as np

rng = np.random.default_rng(0)
arrivals = np.cumsum(rng.exponential(scale=2.0, size=2000)).tolist()
for name, lim in limiters().items():
    allowed = [t for t in arrivals if lim.allow(t)]
    print(f"{name:>15}: allowed {len(allowed)}, most in any 60 s window: {max_in_any_window(allowed, 60)}")
print(f"duration: {arrivals[-1]:.0f} s, token bucket bound C + r*60 = {10 + 10 / 60 * 60:.0f}")
```

Expected output:

```text
   fixed window: allowed 680, most in any 60 s window: 18
    sliding log: allowed 647, most in any 60 s window: 10
sliding counter: allowed 605, most in any 60 s window: 12
   token bucket: allowed 684, most in any 60 s window: 19
duration: 4048 s, token bucket bound C + r*60 = 20
```

Only the sliding log enforces "10 in every 60 seconds" exactly. The sliding counter is off by a little in both directions (12 in its worst window, yet fewer requests overall), in exchange for constant memory. The token bucket stays under its own bound of C + r·T = 20 and admits about 10 per minute on average; that is the contract it offers: "bursts up to C, then rate r".

Deep-dive decisions:

- **Where the counters live.** With many API servers, counters must be shared (an in-memory store such as Redis, with an atomic increment), or each server enforces 1/n of the limit and accepts some error.
- **What to return.** HTTP 429 Too Many Requests with a Retry-After header, so well-behaved clients back off.
- **Cost-based limits.** An LLM endpoint should limit tokens, not only requests: call `TokenBucket.allow(t, cost=n_tokens)`, so one 100,000-token request spends as much budget as 100 requests of 1,000 tokens.

### Step 3: the news feed, three ways

A synthetic social network of 1,000 users, each following 20 others, with heavy-tailed popularity: a few users have hundreds of followers, the median user has a handful. We replay the same workload of 2,000 posts and 20,000 timeline reads (a 10:1 read/write ratio) against each strategy.

```mermaid
flowchart LR
  P[New post] --> F{Author has more than T followers?}
  F -->|no| Push[Copy into each follower's inbox]
  F -->|yes| Own[Store in author's list only]
  R[Read timeline] --> I[Own inbox]
  R --> CL[Lists of followed celebrities]
  I --> M[Merge newest first]
  CL --> M
```

```python
from news_feed import invert, make_follow_graph, simulate

graph = make_follow_graph(n_users=1000, follows_each=20, seed=0)
followers = invert(graph)
counts = sorted((len(followers[u]) for u in graph), reverse=True)
print("top follower counts:", counts[:5], " median:", int(np.median(counts)))

results = {}
for strategy, threshold in [("pull", 0), ("push", 0), ("hybrid", 400)]:
    svc, timelines = simulate(graph, strategy, n_posts=2000, n_reads=20000, celebrity_threshold=threshold)
    results[strategy] = timelines
    print(f"{strategy:>6}: writes {svc.writes:>6,}  reads {svc.reads:>7,}  "
          f"total {svc.writes + svc.reads:>7,}  worst single post {svc.max_post_writes} writes")

assert results["pull"] == results["push"] == results["hybrid"]
print("all three strategies return identical timelines")
```

Expected output:

```text
top follower counts: [959, 808, 639, 552, 488]  median: 7
  pull: writes  2,000  reads 400,000  total 402,000  worst single post 1 writes
  push: writes 36,485  reads  20,000  total  56,485  worst single post 809 writes
hybrid: writes 32,081  reads  97,434  total 129,515  worst single post 357 writes
all three strategies return identical timelines
```

Read the table as a designer:

- **Pull** is cheap to write and expensive to read: every view touches 20 lists. At 10 reads per post it costs 7 times more work than push.
- **Push** does the least total work here, but one post cost 809 writes, and on a real network with accounts of 100 million followers a single post means 100 million writes that must finish in seconds.
- **Hybrid** with threshold 400 (6 accounts are "celebrities") caps the worst post at 357 writes and pays with more reads, because in this small graph most users follow at least one celebrity. The right threshold is a measured trade-off between tail write cost and read cost, not a constant.

The same choice appears in ML as batch versus online prediction: precompute every user's recommendations nightly (push), or compute them when the user opens the app (pull). [15.14](../14-ml-system-design/README.md) works through it.

### Step 4: autocomplete, traversal versus cached top-k

A query log of 20,000 searches drawn from 40 distinct queries with Zipf-like popularity:

```python
from autocomplete_trie import Trie, sample_query_log

log = sample_query_log(20_000, seed=0)
plain, cached = Trie(), Trie(cache_k=5)
for q in log:
    plain.add(q)
    cached.add(q)

for prefix in ["m", "mac", "re"]:
    plain.nodes_visited = cached.nodes_visited = 0
    a, b = plain.top_k(prefix, 3), cached.top_k(prefix, 3)
    assert a == b
    print(f"{prefix!r:>6}: {a}")
    print(f"        nodes visited: traversal {plain.nodes_visited}, cached {cached.nodes_visited}")
```

Expected output:

```text
   'm': [('markov chain', 4584), ('map reduce', 1608), ('machine translation', 781)]
        nodes visited: traversal 218, cached 1
 'mac': [('machine translation', 781), ('machine learning course', 511), ('machine learning', 230)]
        nodes visited: traversal 35, cached 3
  're': [('recurrent neural network', 540), ('retrieval augmented generation', 268), ('relu', 257)]
        nodes visited: traversal 92, cached 2
```

With 40 queries the traversal is still fast; with a billion queries the subtree under "m" holds a large share of all of them and the traversal cannot run in the 100 ms or so a keystroke allows. The cached version does |prefix| steps regardless. The price is memory (k entries per node) and update cost (each insert touches every node on its path), which is why production systems rebuild the trie offline from the query log, say hourly, and serve it read-only from memory, sharded by prefix.

## Use it

In practice you assemble these designs from standard parts. Python's standard library has small versions of three of them.

A relational table with a unique index replaces the shortener's dictionaries; the database enforces uniqueness for you:

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE links (id INTEGER PRIMARY KEY, url TEXT UNIQUE NOT NULL)")

def db_shorten(url: str) -> str:
    db.execute("INSERT OR IGNORE INTO links (url) VALUES (?)", (url,))
    (row_id,) = db.execute("SELECT id FROM links WHERE url = ?", (url,)).fetchone()
    return base62_encode(62**6 + row_id)

c1 = db_shorten("https://example.com/x")
c2 = db_shorten("https://example.com/y")
print(c1, c2, db_shorten("https://example.com/x") == c1)
(url,) = db.execute("SELECT url FROM links WHERE id = ?", (base62_decode(c2) - 62**6,)).fetchone()
print(url)
```

Expected output:

```text
1000001 1000002 True
https://example.com/y
```

`heapq.merge` is the k-way merge inside `FeedService.timeline`, and a sorted list with `bisect` gives prefix search without a trie: all strings with prefix p sit in one contiguous run of the sorted list.

```python
import bisect
import heapq
from collections import Counter

freq = Counter(log)
words = sorted(freq)

def prefix_top_k(prefix: str, k: int):
    lo = bisect.bisect_left(words, prefix)
    hi = bisect.bisect_left(words, prefix + "\U0010ffff")   # just past the last match
    return heapq.nsmallest(k, ((w, freq[w]) for w in words[lo:hi]), key=lambda x: (-x[1], x[0]))

for prefix in ["m", "mac", "re", "zzz"]:
    assert prefix_top_k(prefix, 3) == plain.top_k(prefix, 3)
print("bisect + heapq agree with the trie on every prefix tried")
```

Expected output:

```text
bisect + heapq agree with the trie on every prefix tried
```

The sorted list is simpler and smaller; it still scans the whole matching range, so it has the same cost problem as the trie traversal. Production systems use specialised stores (Redis for counters, a key-value store for links, an in-memory prefix index for autocomplete), but each is one of the data structures above with replication and partitioning added.

## Common mistakes

- **Designing before estimating.** "We need Cassandra" before anyone computed 231 writes/s. Do the arithmetic first; most systems are smaller than their designers fear, and a few are much bigger.
- **Trusting a hash to be unique.** Truncated hashes collide at about the square root of the space (the birthday bound). Always check on insert.
- **Fixed windows for strict limits.** They allow 2L across a boundary. Use a sliding log when the limit is a hard contract, a token bucket when bursts are acceptable.
- **Push fan-out without a celebrity plan.** The average fan-out looks fine; the maximum takes the system down. Look at the tail of the follower distribution, not the mean.
- **Per-request computation of something that changes hourly.** Autocomplete suggestions, popular-item lists and many recommendations can be precomputed and served from memory.

## Summary

- Work every design in the same order: requirements, estimates, API and data, diagram, deep dive, bottlenecks.
- URL shortener: a read-heavy key-value store; 7 base62 characters give 3.5 × 10¹² codes; counter ids are unique but guessable, hashed ids collide at about √N links and need a check.
- Rate limiters: fixed window (cheap, 2L at boundaries), sliding log (exact, memory per request), sliding counter (approximate, two counters), token bucket (≤ C + r·T in any interval of length T).
- News feed: pull costs reads, push costs writes, and the hybrid caps the worst-case fan-out from accounts with huge followings.
- Autocomplete: a trie with a cached top k per node answers in O(|prefix|); exact under increase-only counts, otherwise rebuilt periodically.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly. Chapter 1, "Reliable, Scalable, and Maintainable Applications" (the Twitter home timeline example and its 2012 load figures, from Krikorian's QCon talk "Timelines at Scale").
- Xu, A. (2020). *System Design Interview: An Insider's Guide*. Independently published. (Chapters on rate limiters, URL shorteners, news feeds and autocomplete; this chapter's numbers are its own.)
- Turner, J. S. (1986). New directions in communications (or which way to the information age?). *IEEE Communications Magazine*, 24(10), 8–15. (The leaky-bucket idea for traffic policing.)
- de la Briandais, R. (1959). File searching using variable length keys. *Proceedings of the Western Joint Computer Conference*, 295–298.
- Fredkin, E. (1960). Trie memory. *Communications of the ACM*, 3(9), 490–499. https://doi.org/10.1145/367390.367400
- Fielding, R., Nottingham, M., Reschke, J. (2022). HTTP Semantics. RFC 9110. https://www.rfc-editor.org/rfc/rfc9110 (Status codes 301 and 302.) Nottingham, M., Fielding, R. (2012). Additional HTTP Status Codes. RFC 6585. https://www.rfc-editor.org/rfc/rfc6585 (Status code 429.)

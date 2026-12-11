# 15.12 Software architecture styles

> Track: **Deep** · Time: ~90 min · Prerequisites: [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md), [15.7 Transactions and isolation](../07-transactions/README.md), [15.10 Stream processing](../10-stream-processing/README.md), [15.11 A method for system design](../11-system-design-method/README.md)
>
> You will be able to: compare monolith, microservices, event-driven and serverless designs with numbers (availability, tail latency, cold starts, break-even cost), run a saga with compensations, build an event-sourced store with CQRS projections that can be rebuilt and queried as of any past moment, show why dual writes diverge and a log does not, and describe what "unbundling the database" means for a feature store or model registry.

This chapter accompanies chapter 12 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "The Future of Data Systems", and the architecture material that surrounds it. Text is paraphrased; the models and the event-sourcing example are our own. Where the chapter gives prices or latencies they are labelled illustrative parameters, not any provider's real numbers, because those change.

**Origin.** Parnas argued in 1972 that modules should be cut so that each hides a design decision ([Parnas 1972](#references)). Conway observed in 1968 that organisations design systems that mirror their own communication structure ([Conway 1968](#references)). Garcia-Molina and Salem introduced sagas, long transactions split into steps with compensating actions, in 1987 ([Garcia-Molina and Salem 1987](#references)). Meyer's command-query separation (1988) is the root of CQRS, which Greg Young named and developed around 2010; event sourcing was described by Fowler in 2005 ([Fowler 2005](#references)). The end-to-end argument that DDIA uses for correctness is from Saltzer, Reed and Clark (1984) ([Saltzer et al. 1984](#references)). Berkeley researchers set out the case for serverless computing in 2019 ([Jonas et al. 2019](#references)); Fowler and Lewis's 2014 article popularised the microservice style ([Lewis and Fowler 2014](#lewis-fowler)).

## Why this matters

An ML platform is a distributed system whether or not anybody designed it as one. The training pipeline, the feature store, the model registry, the serving fleet and the monitoring jobs are separate programs that have to agree about facts: which model version is in production, which features a user had at the time of a prediction, which labels have arrived. Choosing how they communicate decides what breaks. Serve a model from inside the web application and a bad deployment of one takes down the other; put it behind a network call and you gained isolation, lost a millisecond or two, and added a failure mode. Update a database and a search index with two writes and they will, sometimes, disagree forever. Store only the current stage of each model and you cannot answer "what was in production when this prediction was made?", which is the question an incident review or an auditor asks first. This chapter gives you the vocabulary of the four common styles, the numbers that separate them, and one worked pattern, event sourcing, that makes "what happened, in what order" the primary data.

## Intuition

The same small shop can be built four ways.

- **Monolith.** One program with modules for catalogue, orders, payment and shipping, one database. A purchase is one function call and one database transaction. Deploying means deploying everything; scaling means running more copies of everything.
- **Microservices.** Each module is its own program with its own database, called over the network. Teams can deploy and scale them separately, and one crashing does not necessarily crash the others. A purchase now spans three databases, so there is no single transaction: you need a protocol such as a saga.
- **Event-driven.** Services do not call each other; they publish facts ("OrderPlaced") to a log or broker, and whoever cares reacts. Producers do not know their consumers, so adding a consumer needs no change to the producer. The price is that the flow of a purchase is spread over several programs and delivered at least once.
- **Serverless.** The code is a set of short, stateless functions started by requests or events; the platform starts and stops instances, including none at all when idle, and bills for use. You give up control of the machine and of startup latency.

None is better in general. A modular monolith is a sound default for a small team: in-process calls cost nanoseconds, transactions are free, and well-drawn module boundaries (Parnas) let you split a module off later if one part really needs separate scaling or separate teams (Conway).

```mermaid
flowchart LR
    subgraph Monolith
      A[web + catalogue + orders + payment] --> DB[(one database)]
    end
    subgraph Microservices
      W[gateway] --> O[orders] --> OD[(orders db)]
      W --> P[payment] --> PD[(payment db)]
      W --> I[inventory] --> ID[(inventory db)]
    end
    subgraph Event-driven
      O2[orders] -->|OrderPlaced| L{{log}}
      L --> P2[payment]
      L --> I2[inventory]
      L --> S[search index]
    end
```

## The idea, precisely

### The cost of a network hop

Splitting a process into services replaces function calls with network calls. Two numbers change. If a request needs *k* services in series and each is available with probability *a* independently, the request succeeds with probability *a*<sup>k</sup>. For *k* = 10 and *a* = 0.999 that is 0.990: ten "three nines" services in a chain are one "two nines" system. Retries help only when the call is idempotent and failures are independent, giving 1 − (1 − *a*)<sup>n</sup> for *n* attempts. Latency adds up: each hop adds a network round trip plus the callee's own variable latency, and the slow tail of a chain is what users feel. Step 1 measures both.

### Four uses of events

Events in a system serve different purposes, and mixing them up causes trouble. An **event notification** says "something happened, ask me for details". **Event-carried state transfer** puts enough data in the event that consumers need no callback and can keep a local copy. **Event sourcing** goes further: the sequence of events is the system of record, and the current state is derived. **Commands** ("charge this card") are requests that may be refused; events are facts about the past that cannot be.

With events, a multi-step business process can be organised by **choreography** (each service reacts to the others' events, nobody is in charge) or by **orchestration** (one coordinator tells services what to do next). Delivery is at least once, so every handler must tolerate repeats: see the idempotence discussion in [15.10](../10-stream-processing/README.md). To publish an event reliably as part of a local transaction, the **outbox pattern** writes the event to a table in the same database transaction as the state change, and a separate relay publishes it from there; this avoids the two-writes problem of Step 5.

### Sagas

A saga splits a business transaction into local transactions *T*₁ … *T*ₙ, each with a compensating transaction *C*ᵢ that semantically undoes it. If *T*ᵢ fails, run *C*ᵢ₋₁, …, *C*₁ in reverse. A saga gives atomicity of outcome (all steps took effect, or all were compensated) but **no isolation**: other transactions can read the intermediate states. Steps that cannot be undone (an email, a shipment already on a truck) must be placed after the point beyond which the saga only moves forward. The alternative, two-phase commit across services ([15.8](../08-consistency-and-consensus/README.md)), keeps isolation but blocks when the coordinator fails.

### Serverless

A function-as-a-service platform runs your code per event on demand. Scale-to-zero means an idle function costs nothing; a request that finds no warm instance pays a **cold start** while one is created. Functions are stateless between calls and run for a limited time, so state lives in external services. The cost model has two parts: compute time (memory × duration) and a per-request fee. Because the pay-per-use price of a busy second is higher than the amortised price of a second on an always-on instance that is kept busy enough, there is a request volume above which the always-on instance is cheaper, which Step 2 computes.

### CQRS and event sourcing

**Command-query responsibility segregation** uses a different model for writing than for reading. The write side validates commands against a consistent view of the data and decides what happens; the read side holds denormalised views built for the queries the application asks. They are connected by events, so the read side is **eventually consistent**: a query right after a command may still show the old state, which is the read-your-writes anomaly of [15.5](../05-replication/README.md).

**Event sourcing** stores only the events. A **stream** is the event sequence of one aggregate (an entity that guards an invariant, here one model name). The current state is `replay(events)`, a fold from the empty state. A command handler reads the stream, replays it, decides which events to produce, and appends them with the **expected version**: the append succeeds only if nobody else appended in between (optimistic concurrency, the "lost update" protection of [15.7](../07-transactions/README.md)). Properties that follow:

- **Audit and time travel for free.** Any past state is a replay of a prefix.
- **New read models any time.** Replay the log into a new projection.
- **Cost: schema evolution.** Events are never rewritten, so old payload shapes live forever; readers **upcast** old events to the current shape ([15.4](../04-encoding-and-evolution/README.md)).
- **Cost: reads are not free.** Long streams need snapshots; and deleting personal data from an immutable log needs a plan (for example per-user encryption keys that are destroyed on request, or keeping personal data out of events).

### Unbundling the database

A database bundles storage, indexes, a replication log, caches and materialised views, under one transaction manager. Kleppmann's argument in DDIA chapter 12 is that a data system today is a set of specialised stores (an OLTP database, a search index, a cache, a data warehouse, a feature store), and the real question is how to keep them consistent with each other. The fragile way is **dual writes**: the application writes to each store itself. Two concurrent clients can order their writes differently at different stores, so the stores permanently disagree, and a crash between the two writes leaves one behind, with no one noticing. The robust way is to have one **log** of changes as the system of record, in one agreed order, with every other store a **derived view** maintained by consuming it. That makes derived data replaceable: fix a bug in the indexing code, replay the log into a new index, switch over (one log replayed through one code path, the alternative to the "lambda architecture" with its two parallel code paths, often called the kappa architecture, [Kreps 2014](#references)). It also moves the hard requirement: the log itself must have a single order, which is total order broadcast ([15.8](../08-consistency-and-consensus/README.md)).

Two further ideas from the chapter. **Integrity versus timeliness**: a derived view may be late (timeliness is eventual) but must never be wrong in a way that violates a constraint (integrity); uniqueness, for example, can be enforced by routing all requests for a key through one partition of the log and processing them in order. And the **end-to-end argument**: a lower layer's exactly-once guarantee does not cover a client that retries after a timeout, so give every request an idempotency key that the *application* checks, rather than trusting the infrastructure.

## Build it

The code is in [`src/arch_models.py`](src/arch_models.py), [`src/saga_sim.py`](src/saga_sim.py), [`src/event_sourcing.py`](src/event_sourcing.py), [`src/sqlite_event_store.py`](src/sqlite_event_store.py) and [`src/unbundled_log.py`](src/unbundled_log.py).

### Step 1: what a hop costs, in availability and latency

First the availability of a request through *k* services in series, each 99.9 percent available, with and without two retries per call. Then the latency of *k* sequential calls whose individual latency is lognormal with a median of 20 ms (a convenient model of a long-tailed distribution; the shape is an assumption), measured by simulation.

```python
from arch_models import chain_availability, chain_latency, per_service_target, with_retries

print(f"{'services in series':<20}{'availability':>14}{'with 2 retries each':>21}{'p50 ms':>9}{'p99 ms':>9}{'sum of single p99s':>20}")
for k in (1, 3, 5, 10):
    lat = chain_latency(k, median_ms=20.0, sigma=0.6)
    print(f"{k:<20}{chain_availability(0.999, k):>14.4%}{chain_availability(with_retries(0.999, 3), k):>21.6%}"
          f"{lat['p50']:>9.0f}{lat['p99']:>9.0f}{lat['sum_of_single_p99']:>20.0f}")
print(f"to keep 99.9% overall through 10 serial services, each needs {per_service_target(0.999, 10):.5%}")
```

```text
services in series    availability  with 2 retries each   p50 ms   p99 ms  sum of single p99s
1                         99.9000%          100.000000%       20       81                  81
3                         99.7003%          100.000000%       67      159                 244
5                         99.5010%          100.000000%      115      227                 408
10                        99.0045%           99.999999%      234      382                 815
to keep 99.9% overall through 10 serial services, each needs 99.99000%
```

Each added hop costs availability multiplicatively, and the chain's latency adds up because the calls are sequential: the network part of a hop is around a millisecond in one datacenter ([15.11](../11-system-design-method/README.md)) plus serialisation, and the tail comes from each callee's own variability. The p99 of the whole chain is well below the sum of the individual p99s (it is unlikely that every call is slow at once), but it rises steadily; and these numbers assume independent failures and no shared dependency, which flatters the microservice case. Real outages are often correlated (a bad deploy, a full network link). The figures do not say "avoid microservices"; they say each service boundary has a price that must buy something: independent deployment, independent scaling, fault isolation or team autonomy.

### Step 2: serverless: cold starts and the break-even point

For one function instance that stays warm for `keep_warm` seconds after each request, with Poisson arrivals, the chance that a request arrives to a cold instance is the chance that the gap since the previous request exceeds `keep_warm`: exp(−rate × keep_warm). We check the formula by simulation, then find the monthly volume at which an always-on instance becomes cheaper than pay-per-use, using illustrative prices. The always-on side must be able to carry the volume: an instance that runs one request at a time and takes 0.2 s per request saturates at 5 requests per second, so we give each instance four concurrent request slots, plan it for at most 60% busy, and add instances as the load grows ([15.11](../11-system-design-method/README.md)).

```python
from arch_models import (always_on_cost, break_even_requests, cold_start_fraction, instances_needed,
                         serverless_cost, simulate_cold_fraction)

print(f"{'requests per second':<22}{'formula':>9}{'simulated':>11}   (instance kept warm for 60 s)")
for rate in (0.001, 0.01, 0.1, 1.0):
    print(f"{rate:<22}{cold_start_fraction(rate, 60):>9.3f}{simulate_cold_fraction(rate, 60):>11.3f}")

# illustrative parameters, not real prices: 0.05 per instance-hour; 0.00002 per GB-second; 0.40 per million requests.
# One always-on instance runs 4 requests at once and is planned for at most 60% busy.
args = dict(duration_s=0.2, memory_gb=0.5, price_per_gb_second=0.00002, price_per_million_requests=0.4)
instance = always_on_cost(1, 0.05)
n_star = break_even_requests(instance, **args)
capacity = 4 * 0.6 / 0.2 * 730 * 3600
print(f"always-on instance: {instance:.2f} per month, carries {capacity:,.0f} requests per month at 60% busy; "
      f"serverless costs the same at {n_star:,.0f} (about {n_star / (730 * 3600):.1f} per second on average)")
for requests in (1e5, 1e6, 1e7, 1e8):
    n = instances_needed(requests, 0.2)
    print(f"{requests:>13,.0f} requests per month: serverless {serverless_cost(requests, **args):>7.2f}  "
          f"vs {n} always-on instance(s) {always_on_cost(n, 0.05):>7.2f}")
```

```text
requests per second     formula  simulated   (instance kept warm for 60 s)
0.001                     0.942      0.942
0.01                      0.549      0.547
0.1                       0.002      0.003
1.0                       0.000      0.000
always-on instance: 36.50 per month, carries 31,536,000 requests per month at 60% busy; serverless costs the same at 15,208,333 (about 5.8 per second on average)
      100,000 requests per month: serverless    0.24  vs 1 always-on instance(s)   36.50
    1,000,000 requests per month: serverless    2.40  vs 1 always-on instance(s)   36.50
   10,000,000 requests per month: serverless   24.00  vs 1 always-on instance(s)   36.50
  100,000,000 requests per month: serverless  240.00  vs 4 always-on instance(s)  146.00
```

At a request every 1,000 seconds nearly every request is cold; at one per second almost none are. So serverless is a good fit for rare, bursty or unpredictable work (a nightly retraining trigger, a webhook) and a poor fit for latency-critical inference that is called constantly and whose model takes seconds to load. With one instance the crossover is at 15.2 million requests a month, well inside what that instance can carry (31.5 million at 60% busy); at 100 million, four instances are needed and still beat pay-per-use. Had we left the instance at one request at a time (concurrency 1, `instances_needed(..., concurrency=1)`), it would saturate at 5 requests per second, below the 5.8 per second break-even, and thirteen instances would be needed at 100 million requests: the always-on side loses its advantage, and serverless wins at every volume with these prices. The crossover is a property of the prices and the concurrency you plug in; the method (set the two cost lines equal) is what carries over. Capacity and quotas, GPU availability and execution limits differ by provider and change, so check current documentation.

### Step 3: a saga, and what it does not isolate

An order has three local transactions: reserve stock, charge the card, create the shipment. We inject a failure at each step in turn and compare the final state with the starting state.

```python
from saga_sim import order_steps, order_world, run_saga

print("start:", order_world())
for fail_at in (None, 0, 1, 2):
    world = order_world()
    res = run_saga(order_steps(), world, fail_at)
    print(f"\nfail_at={fail_at}: {res.status}")
    print("  trace:", " | ".join(res.trace))
    print("  final:", world)
world = order_world()
res = run_saga(order_steps(), world, fail_at=2)
print("\nwhat a reader sees while the failing saga runs (stock, balance, shipments):")
for t, snap in zip(res.trace, res.visible_states):
    print(f"  after '{t}': stock={snap['stock']} balance={snap['balance']} shipments={snap['shipments']}")
```

```text
start: {'stock': 5, 'reserved': 0, 'balance': 100, 'shipments': []}

fail_at=None: completed
  trace: do reserve stock | do charge card | do create shipment
  final: {'stock': 3, 'reserved': 2, 'balance': 40, 'shipments': [2]}

fail_at=0: compensated
  trace: FAILED reserve stock
  final: {'stock': 5, 'reserved': 0, 'balance': 100, 'shipments': []}

fail_at=1: compensated
  trace: do reserve stock | FAILED charge card | undo reserve stock
  final: {'stock': 5, 'reserved': 0, 'balance': 100, 'shipments': []}

fail_at=2: compensated
  trace: do reserve stock | do charge card | FAILED create shipment | undo charge card | undo reserve stock
  final: {'stock': 5, 'reserved': 0, 'balance': 100, 'shipments': []}

what a reader sees while the failing saga runs (stock, balance, shipments):
  after 'do reserve stock': stock=3 balance=100 shipments=[]
  after 'do charge card': stock=3 balance=40 shipments=[]
  after 'FAILED create shipment': stock=3 balance=40 shipments=[]
  after 'undo charge card': stock=3 balance=100 shipments=[]
  after 'undo reserve stock': stock=5 balance=100 shipments=[]
```

When any step fails the world returns to the starting state, and when none fails all three effects are in place: atomicity of outcome. The last listing shows what is missing, isolation. From the first step until the last undo, the stock has been taken or the card charged (balance 40 at the failure, stock still 3 until the very last line), and an observer sees a customer who has paid and has nothing on the way, or a product that appears sold out. Designs that live with sagas make this state visible and meaningful ("pending") instead of hiding it.

### Step 4: event sourcing and CQRS, on a model registry

The domain: a registry of model versions per model name, with the rule that at most one version of a model is in `production`. Events are `VersionRegistered` and `StageChanged`. Commands are `Register` and `Promote`. Promoting a new version to production also archives the old one, in the same atomic append.

```python
from event_sourcing import (AuditTrail, CommandRejected, ConcurrencyError, CurrentStages, EventStore, StageIndex,
                            decide, handle, replay)

store = EventStore()
for cmd in [{"type": "Register", "model": "fraud", "version": 1, "metrics": {"accuracy": 0.90}},
            {"type": "Register", "model": "fraud", "version": 2, "metrics": {"accuracy": 0.93}},
            {"type": "Promote", "model": "fraud", "version": 1, "to": "production"},
            {"type": "Promote", "model": "fraud", "version": 2, "to": "production"},
            {"type": "Register", "model": "ranker", "version": 1, "metrics": {"accuracy": 0.81}}]:
    handle(store, cmd)

print("the log:")
for e in store.log:
    print(f"  #{e.seq} {e.stream} v{e.version}: {e.type} {e.data}")
state = replay(store.read("fraud"))
print("state of 'fraud' = replay of its stream:", state.stages, "| production version:", state.production())

try:
    handle(store, {"type": "Promote", "model": "fraud", "version": 1, "to": "production"})
except CommandRejected as e:
    print("rejected:", e)
```

```text
the log:
  #0 fraud v1: VersionRegistered {'version': 1, 'metrics': {'accuracy': 0.9}}
  #1 fraud v2: VersionRegistered {'version': 2, 'metrics': {'accuracy': 0.93}}
  #2 fraud v3: StageChanged {'version': 1, 'to': 'production'}
  #3 fraud v4: StageChanged {'version': 1, 'to': 'archived'}
  #4 fraud v5: StageChanged {'version': 2, 'to': 'production'}
  #5 ranker v1: VersionRegistered {'version': 1, 'metrics': {'accuracy': 0.81}}
state of 'fraud' = replay of its stream: {1: 'archived', 2: 'production'} | production version: 2
rejected: archived versions cannot be promoted
```

Nothing but events was stored; the state is a fold over them. Promoting version 2 produced two events (archive 1, production 2) and the rejected command left no trace. Now two clients both read the stream, both decide to put a different version in production, and both try to append.

```python
handle(store, {"type": "Register", "model": "ranker", "version": 2})
evs = store.read("ranker")
seen_version, state = len(evs), replay(evs)                    # both clients read here
a = decide(state, {"type": "Promote", "model": "ranker", "version": 1, "to": "production"})
b = decide(state, {"type": "Promote", "model": "ranker", "version": 2, "to": "production"})
store.append("ranker", a, seen_version)                         # client A wins the race
try:
    store.append("ranker", b, seen_version)                     # client B used a stale view
except ConcurrencyError as e:
    print("client B refused:", e)
    handle(store, {"type": "Promote", "model": "ranker", "version": 2, "to": "production"})   # retry on fresh state
print("ranker stages:", replay(store.read("ranker")).stages)
print("versions in production:", sum(s == "production" for s in replay(store.read("ranker")).stages.values()))
```

```text
client B refused: ranker: expected version 2, found 3
ranker stages: {1: 'archived', 2: 'production'}
versions in production: 1
```

Client B did not overwrite A's decision; it was refused, re-read, saw that version 1 was already in production, and its retry archived it. The invariant "at most one production version" held without any lock, only the version check on append. Now the read side. Three projections consume the global log; none has run yet.

```python
cur, index, audit = CurrentStages(), StageIndex(), AuditTrail()
print("query before the projections have run:", cur.stage_of("fraud", 2), "| lag:", cur.lag(store), "events")
for p in (cur, index, audit):
    p.catch_up(store, limit=4)
print("after 4 events:  fraud v2 is", cur.stage_of("fraud", 2), "| lag:", cur.lag(store))
for p in (cur, index, audit):
    p.catch_up(store)
print("after catching up: fraud v2 is", cur.stage_of("fraud", 2), "| lag:", cur.lag(store))
print("production now:", sorted(index.index["production"]))
before = (dict(cur.by_model), {k: set(v) for k, v in index.index.items()})
for p in (cur, index, audit):
    p.rebuild(store)
print("rebuilt from scratch equals the incremental views:", before == (dict(cur.by_model), index.index))
print("audit trail:")
for line in audit.lines[:6]:
    print("  ", line)
```

```text
query before the projections have run: None | lag: 10 events
after 4 events:  fraud v2 is staging | lag: 6
after catching up: fraud v2 is production | lag: 0
production now: [('fraud', 2), ('ranker', 2)]
rebuilt from scratch equals the incremental views: True
audit trail:
   #0 fraud v1 registered with {'accuracy': 0.9}
   #1 fraud v2 registered with {'accuracy': 0.93}
   #2 fraud v1 -> production
   #3 fraud v1 -> archived
   #4 fraud v2 -> production
   #5 ranker v1 registered with {'accuracy': 0.81}
```

The read side is stale by design until it catches up: a query issued right after a command can miss the command, which is the read-your-writes anomaly again, so a UI must either read from the write side after writing or wait for the projection to reach the command's log position. Rebuilding gives the same views, so a projection is disposable. Two more consequences: any past state is a replay of a prefix, and a new read model can be added years later. We add an old event in schema 1 (a single `accuracy` field), which the reader upcasts, and replay a prefix of the `fraud` stream.

```python
from event_sourcing import Event, upcast

old = Event(len(store.log), "legacy", 1, "VersionRegistered", {"version": 1, "accuracy": 0.95}, schema=1)
store.log.append(old)
store.streams["legacy"] = [old]
print("old event as stored  :", old.data)
print("old event after upcast:", upcast(old).data)
print("state replayed from the old stream:", replay(store.read("legacy")).metrics)
print("fraud as it was after its first three events:", replay(store.read("fraud")[:3]).stages)
```

```text
old event as stored  : {'version': 1, 'accuracy': 0.95}
old event after upcast: {'version': 1, 'metrics': {'accuracy': 0.95}}
state replayed from the old stream: {1: {'accuracy': 0.95}}
fraud as it was after its first three events: {1: 'production', 2: 'staging'}
```

### Step 5: dual writes versus a log

Two clients each set the same value in two stores (say the database and the search index): client 1 writes 1 to A then B, client 2 writes 2 to A then B. There are six ways their four steps can interleave. We enumerate all of them.

```python
from unbundled_log import DerivedView, dual_write_outcomes, index_fold_v1, index_fold_v2, log_based_outcomes

dw = dual_write_outcomes()
print("dual writes   : final (A, B) over the 6 interleavings:", dict(sorted(dw.items())))
print("                interleavings where the stores disagree:", sum(n for (a, b), n in dw.items() if a != b), "of", sum(dw.values()))
lg = log_based_outcomes()
print("single log    : final (A, B) over both append orders:", dict(sorted(lg.items())))
print("                interleavings where the stores disagree:", sum(n for (a, b), n in lg.items() if a != b), "of", sum(lg.values()))
```

```text
dual writes   : final (A, B) over the 6 interleavings: {(1, 1): 2, (1, 2): 1, (2, 1): 1, (2, 2): 2}
                interleavings where the stores disagree: 2 of 6
single log    : final (A, B) over both append orders: {(1, 1): 1, (2, 2): 1}
                interleavings where the stores disagree: 0 of 2
```

In one third of the interleavings the two stores end up holding different values and stay that way, and no error is raised anywhere. With one log, both stores apply the same sequence, so they can only differ in how far they have caught up, never in what they hold. The other benefit of derived views: fixing a bug is a replay.

```python
docs = [(1, "Hello World"), (2, "hello there"), (3, "Search ENGINES")]
index = DerivedView(index_fold_v1, dict)
index.catch_up(docs)
print("buggy index (case-sensitive): 'hello' ->", index.state.get("hello"), "| 'Hello' ->", index.state.get("Hello"))
fixed = DerivedView(index_fold_v2, dict)
fixed.rebuild(docs)                                         # new code, same log; the old index is untouched until we switch
print("rebuilt index                : 'hello' ->", fixed.state.get("hello"))
docs.append((4, "HELLO again"))
fixed.catch_up(docs)
print("after a new log record       : 'hello' ->", fixed.state.get("hello"), "| position", fixed.position)
```

```text
buggy index (case-sensitive): 'hello' -> {2} | 'Hello' -> {1}
rebuilt index                : 'hello' -> {1, 2}
after a new log record       : 'hello' -> {1, 2, 4} | position 4
```

## Use it

Production event stores are ordinary databases with an append-only table and a uniqueness constraint. The standard library's `sqlite3` is enough to show it: `UNIQUE (stream, version)` makes optimistic concurrency the database's job, and a multi-event append is one transaction.

```python
from sqlite_event_store import SqliteEventStore

db = SqliteEventStore()
for cmd in [{"type": "Register", "model": "fraud", "version": 1, "metrics": {"accuracy": 0.90}},
            {"type": "Register", "model": "fraud", "version": 2, "metrics": {"accuracy": 0.93}},
            {"type": "Promote", "model": "fraud", "version": 1, "to": "production"},
            {"type": "Promote", "model": "fraud", "version": 2, "to": "production"}]:
    handle(db, cmd)
print("same events as the in-memory store:",
      [(e.type, e.data) for e in db.read("fraud")] == [(e.type, e.data) for e in store.read("fraud")])
print("state from sqlite:", replay(db.read("fraud")).stages)
try:
    db.append("fraud", [("StageChanged", {"version": 2, "to": "staging"})], expected_version=2)   # stale version
except ConcurrencyError as e:
    print("stale append refused by the UNIQUE constraint:", e)
print("rows after the refused append:", db.version("fraud"))
cur2 = CurrentStages()
cur2.catch_up(db)
print("projection over sqlite:", cur2.by_model)
```

```text
same events as the in-memory store: True
state from sqlite: {1: 'archived', 2: 'production'}
stale append refused by the UNIQUE constraint: fraud: version 3 already taken
rows after the refused append: 5
projection over sqlite: {'fraud': {1: 'archived', 2: 'production'}}
```

The same ideas exist as products. Purpose-built event stores, Kafka with log compaction and stream processors, and change data capture from an ordinary database (reading its replication log as the stream of events) all implement the "single ordered log feeding derived views" design. CDC is often the most practical route into it, because it turns an existing database into the log without rewriting the application. Names and capabilities of managed offerings change quickly; the design questions (what is the log, who orders it, how are views rebuilt, how are events versioned) do not.

## Common mistakes

1. **Microservices by default.** Splitting before the boundaries are understood gives distributed-system problems (partial failure, no transactions, version skew) without the benefits. Start modular inside one deployable, and split along a seam that has a real reason (a different scaling profile, a different team, a different failure domain).
2. **Distributed monolith.** Services that must be deployed together, share a database, or call each other synchronously in long chains have the costs of both styles. Check the availability product of Step 1.
3. **Dual writes.** Updating two systems from application code cannot be made reliable. Use one source of truth and derive the rest (outbox, CDC, log consumption).
4. **A saga without compensations for every step, or with a non-undoable step in the middle.** Decide the order so that the irreversible step is last, and make every step and compensation idempotent, because both can be retried.
5. **Event sourcing everything.** It suits domains where history is the point (ledgers, registries, audit-sensitive workflows) and costs you schema evolution, replay time and a harder path for deleting personal data. A configuration table does not need it.
6. **Reading from a projection right after writing.** CQRS read models lag. Show the write's result from the command, or wait until the projection has passed the command's log position.

## Summary

- Every service boundary multiplies availabilities, adds latency and removes cross-boundary transactions. It must buy independent deployment, scaling, isolation or autonomy. A modular monolith is a sound default.
- Event-driven systems decouple producers from consumers with a log or broker; delivery is at least once, so handlers must be idempotent, and the outbox pattern publishes events atomically with local state.
- A saga replaces a distributed transaction with local transactions and compensations: atomic in outcome, not isolated.
- Serverless trades control for scale-to-zero and per-use pricing; cold-start probability is exp(−rate × keep-warm) in the simple model, and cost crossover is where the two cost lines meet.
- Event sourcing stores the events and derives the state; appends with an expected version give optimistic concurrency; projections (CQRS read models) are disposable, lag behind, and can be added later; events need upcasting.
- Unbundle databases around one ordered log of changes: dual writes diverge, a log with derived views cannot, and bug fixes become replays. Keep integrity strict and timeliness eventual, and use end-to-end idempotency keys.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- <a id="references"></a>Kleppmann, M. (2017). *Designing Data-Intensive Applications*, chapter 12. O'Reilly.
- Parnas, D. L. (1972). On the criteria to be used in decomposing systems into modules. *Communications of the ACM* 15(12), 1053-1058.
- Conway, M. E. (1968). How do committees invent? *Datamation* 14(4), 28-31.
- Garcia-Molina, H. and Salem, K. (1987). Sagas. *ACM SIGMOD Record* 16(3), 249-259.
- Meyer, B. (1988). *Object-Oriented Software Construction*. Prentice Hall (command-query separation).
- Fowler, M. (2005). Event sourcing. https://martinfowler.com/eaaDev/EventSourcing.html
- Saltzer, J. H., Reed, D. P. and Clark, D. D. (1984). End-to-end arguments in system design. *ACM Transactions on Computer Systems* 2(4), 277-288.
- Jonas, E. et al. (2019). Cloud programming simplified: a Berkeley view on serverless computing. Technical report UCB/EECS-2019-3.
- <a id="lewis-fowler"></a>Lewis, J. and Fowler, M. (2014). Microservices. https://martinfowler.com/articles/microservices.html
- Kreps, J. (2014). Questioning the Lambda Architecture. O'Reilly Radar (the single-log, replay-based alternative, later called the kappa architecture).

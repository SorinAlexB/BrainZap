# 15.10 Stream processing

> Track: **Deep** · Time: ~90 min · Prerequisites: [15.9 Batch processing](../09-batch-processing/README.md), [15.5 Replication](../05-replication/README.md), [15.8 Consistency and consensus](../08-consistency-and-consensus/README.md)
>
> You will be able to: explain how a log-based broker differs from a queue, tell event time from processing time and say why it matters for ML features, compute tumbling, hopping and session windows, tune a watermark against late events and latency, join a stream to a changing table without a race, and say what "exactly-once" really means by running four consumer designs through random crashes.

This chapter accompanies chapter 11 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "Stream Processing". Text is paraphrased; the broker, window, join and crash simulators are our own. They are models: time is a number, there is no network and no disk, and every random choice is seeded, so each run reproduces exactly.

**Origin.** Log-based brokers for high-volume event streams were popularised by Kafka, built at LinkedIn ([Kreps et al. 2011](#references)); Kreps' essay on the log as a unifying abstraction is a good short read ([Kreps 2013](#references)). The vocabulary used here for event time, windows, watermarks and late data comes from the Dataflow model of Akidau and colleagues at Google ([Akidau et al. 2015](#references)). Flink's fault-tolerance scheme, consistent snapshots of operator state and stream positions, builds on the distributed snapshot algorithm of Chandy and Lamport ([Chandy and Lamport 1985](#references); [Carbone et al. 2015](#references)).

## Why this matters

A fraud model wants "the number of card payments by this user in the last ten minutes" as a feature, computed fresh. A recommender wants the click that happened a second ago. A monitoring job wants the share of requests with an empty retrieval result in each five-minute slice. All three are windowed aggregates over an unbounded stream of events, and all three go wrong in the same ways. The phone that was offline sends its events an hour late, so a feature computed by arrival time disagrees with the one computed by event time in the training data (training/serving skew, see [15.14 ML system design](../14-ml-system-design/README.md)). A label such as "the user bought" arrives days after the impression and must be joined to it. A job that crashed and restarted counts the same events twice. This chapter gives the vocabulary and the working simulations to reason about those failures.

## Intuition

A batch job works on a finite file: when it ends, it has seen everything. A stream never ends, so two questions that a batch job never faces appear. First, **how do we move events?** Second, **how do we compute over them when they arrive late and out of order and the job may crash at any moment?**

For the first, picture a **log** like a notebook where producers only ever write on the next free line, and every line has a number, its **offset**. A reader remembers the number of the next line it wants. Two readers can read the same notebook at different speeds; a new reader can start at line zero and replay everything; a crashed reader resumes from the line number it last saved. The older alternative, a **queue** that deletes a message once a consumer acknowledges it, gives none of these: a message is gone after it is read.

For the second, picture a phone game that sends a "level completed" event. The event time is when the player finished the level, on a bus with no signal. The processing time is when the event reaches our servers, ten minutes later. Counting levels completed per minute by the time the servers saw the events counts them in the wrong minute. Counting by event time is right, but a minute is never obviously finished: we can only guess when to stop waiting. That guess is the **watermark**.

```mermaid
flowchart LR
    P1[producer] -->|key hash| L0[(partition 0: offsets 0 1 2 3 ...)]
    P1 --> L1[(partition 1)]
    P2[producer] --> L1
    L0 --> G1[consumer group A: stream job]
    L1 --> G1
    L0 --> G2[consumer group B: archive to files]
    L1 --> G2
    G1 --> S[(state store: counts, windows)]
```

## The idea, precisely

### Moving events: logs versus queues

A **message broker** sits between producers and consumers. Two designs:

- **Acknowledge-and-delete (JMS and AMQP style).** The broker hands each message to one consumer in a pool and removes it on acknowledgement. Load is shared, and messages can be redelivered if the consumer does not acknowledge. But ordering is lost when messages are redelivered or spread across consumers, and nothing can be read twice.
- **Log-based (Kafka style).** A topic is split into **partitions**, each an append-only log. A record is routed to a partition by its key, so all records with the same key are in order relative to each other, and there is no order between partitions. A **consumer group** keeps one **committed offset** per partition; consumers within a group split the partitions. Any number of groups read the same data independently. Retention is by time or size, so the disk acts as a buffer: a slow consumer builds **lag** but loses nothing until retention runs out. Replay is "set the offset back".

**Two design questions for any messaging system.** What happens if producers send faster than consumers can process? The broker can **drop** messages, **buffer** them in a queue (and then you must decide what happens when the queue outgrows memory: spill to disk, or crash), or apply **backpressure** (flow control), which blocks the producer until there is room, as TCP and Unix pipes do. And what happens if a node crashes or goes offline: are messages lost? Durability costs disk writes or replication, so some systems accept loss for lower latency. Brokerless designs (UDP multicast, ZeroMQ, HTTP webhooks) have low latency and put loss handling in the application. Step 7 runs one bursty producer through three of these policies.

A record with a null value can act as a **tombstone** (this key was deleted). **Log compaction** keeps only the latest record per key, so a topic of "key = user id, value = profile" becomes a complete, bounded copy of the current table that anyone can load from offset 0. Real brokers keep a tombstone for a while so that a consumer that lags behind still learns of the delete, then drop it; the simulator in Step 1 drops it together with the key. This is the **stream-table duality**: a table is what you get by applying a changelog from the start; a changelog is what you get by recording every change to a table. **Change data capture** (CDC) turns a database's own replication log into such a stream, so that search indexes, caches and feature stores can follow the database without dual writes.

**Change data capture in practice.** A trigger or the database's replication log turns every insert, update and delete into an entry of a changelog; a consumer applies the entries to its derived copy (a search index, a cache, a feature store). A new consumer cannot replay years of changes, so it starts from a consistent **snapshot** of the table together with the exact log position the snapshot corresponds to (the same recipe as adding a follower in [15.5](../05-replication/README.md)), or from a **compacted** log that keeps only the latest entry per key. Step 8 does both.

### Time

- **Event time**: when the thing happened, as stamped by the producer (a device clock, which may be wrong).
- **Processing time**: when the stream processor handles it. Network delay, retries, offline devices and backlog make processing time later than event time by a variable amount and reorder events.

Windows computed on processing time are simple but change when the job is paused, restarted or replays an old log. Windows computed on event time give the same answer whenever you run them, but you must decide when a window is complete.

**Whose clock?** Event time from a device is unreliable: a phone's clock can be wrong by hours, and it may buffer events and send them much later. DDIA's remedy uses three timestamps: the time the event happened on the device clock, the time the device sent it (device clock), and the time the server received it (server clock). The difference between the last two is the buffering delay plus the device's clock error; subtracting the device's own (send minus event) gap from the server's receive time gives an event time that is wrong only by the network delay. Step 10 tests it. Related: when a job is restarted after an outage and drains its backlog, the processing-time rate of events spikes, which is another reason not to window on processing time.

### Windows

A window groups events of a stream by time interval, usually per key.

- **Tumbling** window: fixed length *w*, no overlap. An event at time *t* falls into exactly one: [⌊t/w⌋·w, ⌊t/w⌋·w + w).
- **Hopping** window: length *w*, a new window every *h* (*h* < *w* gives overlap). With *h* dividing *w*, each event falls into *w/h* windows. Flink and Spark call this "sliding"; DDIA reserves "sliding" for a window defined relative to each event (all events within five minutes of each other).
- **Session** window: no fixed length; events of one key belong together as long as consecutive ones are at most *g* apart (the gap). A session ends after *g* of inactivity. A late event can fall in the gap between two sessions and merge them.

### Watermarks and late events

A **watermark** is the processor's claim that "no event with event time below *W* will arrive". A common heuristic: *W* = (largest event time seen so far) − *b*, a bound *b* on how out of order events can be. A window [s, e) is closed ("fires") when *W* ≥ e. An event that arrives after its window fired is **late**. Options for late events: drop them (and count how many); route them to a side output for repair; or keep the window state for an **allowed lateness** after firing and emit an **updated** result when a late event arrives, which downstream consumers must be able to handle as a correction.

The choice of *b* trades completeness against latency: a large bound waits long (results arrive *b* later than they could) and misses almost nothing; a small bound is fast and drops more. Watermarks from a heuristic are never certain, because a straggler can always appear.

### Uses of stream processing

- **Complex event processing (CEP).** Describe a pattern of events (a sequence, with timing) and match it against a stream, such as three failed logins followed by a success within a minute. The query is stored and the events flow past it, the reverse of a database.
- **Analytics with sketches.** Counts and rates over windows, often approximate using probabilistic structures that use fixed memory: HyperLogLog for distinct counts, count-min sketches for frequencies, Bloom filters for membership ([15.3](../03-storage-engines/README.md)). Approximate is a property of the structure, not of stream processing.
- **Maintaining materialised views.** Keep a cache, index or summary table up to date from a changelog; the derived state is a function of the log ([15.12](../12-architecture-styles/README.md)).
- **Search on streams.** Store the queries, match each new document against them (the reverse of normal search): index the *queries* by their terms so that a document is matched by looking up its words.
- **Actors versus stream processors.** An actor framework manages concurrency and communication of application code, and its messages are usually delivered at most once and may form cycles. A stream processor has durable message storage, acyclic dataflow, deterministic operators and recovery by replay. They overlap, and some frameworks combine them.

Step 9 builds a sketch of each of these.

### Joins on streams

- **Stream-stream join** (for example clicks with the impression they came from): both sides are buffered for a time window and matched by key.
- **Stream-table join** (enrichment: add the user's country to a click): the processor keeps a local copy of the table, updated from its changelog stream, and looks each event up. The catch: the table changes over time and the two streams race. A click that happened before a user moved country may be processed after the update and then gets the new country. The join result depends on processing order, so replaying the same inputs may give a different output. The fix is to make the join **time-dependent**: keep versions of each row with validity times, and look up the version valid at the click's *event* time (an "as-of" join). In ML this is the **point-in-time correct join** that a feature store uses to build training rows without leaking the future.
- **Table-table join** (maintaining a materialised view of a join of two changelog streams) is the same idea applied to both sides.

### Fault tolerance and "exactly-once"

A stream job never finishes, so it cannot be "rerun on failure" as a batch job is. After a crash it restarts from its last position, so some events are seen again. Three behaviours follow:

- **At-most-once**: advance the position first, then process. A crash loses events.
- **At-least-once**: process first, then advance. A crash repeats events.
- **Exactly-once effect**: events may be *processed* more than once, but their *effect* happens once. Two techniques. (1) **Idempotence**: make the effect safe to repeat, for example by storing the offset of the last applied event together with the state in one atomic write, and skipping events at or below it, or by writing to the sink with an upsert keyed by event id. (An offset works as an event id only within one partition of one log: a re-produced event gets a new offset, which is why real systems key on a producer-assigned id.) (2) **Atomic state and position**: take consistent snapshots (checkpoints) of operator state together with the stream offsets, and on failure restore the snapshot and replay from its offsets; or commit output and offset in one transaction. Within one system (Kafka transactions, Flink checkpoints) this gives exactly-once processing; a side effect outside the system, such as an email or a call to an external service, is repeated unless it is itself idempotent. "Exactly-once" is therefore best read as "effectively once".

**How state is recovered.** Spark Streaming cuts the stream into **microbatches** (about a second each) and treats each batch like a small batch job, so its fault tolerance is that of batch processing, and the batch length is also the smallest window and the latency floor. Flink instead inserts **checkpoint barriers** into the stream and snapshots operator state at them, with no batch boundary and lower latency. Both approaches break down if the operator has side effects outside the framework. A processor that keeps state can rebuild it from a replicated **changelog** of its own updates (a compacted topic) or from a replica on another node. Step 11 shows a microbatch runner giving the same answer as per-event processing.

## Build it

Code: [`src/event_log.py`](src/event_log.py) (a partitioned log and consumer groups), [`src/stream_windows.py`](src/stream_windows.py) (events, windows, watermarks), [`src/stream_table_join.py`](src/stream_table_join.py) and [`src/delivery_semantics.py`](src/delivery_semantics.py). Steps 7 to 11 use [`src/stream_extras.py`](src/stream_extras.py) (backpressure, change data capture, sketches, patterns, device clocks, microbatches).

### Step 1: a log, consumer groups, replay and compaction

We write profile updates for five users into a three-partition topic, read them with two groups, rewind one, and compact.

```python
from event_log import AckQueue, Broker

broker = Broker(partitions=3)
for i in range(15):
    broker.produce(f"user{i % 5}", f"profile-v{i}")
broker.produce("user3", None)                                   # a tombstone: user3 deleted
print("records per partition:", [len(log) for log in broker.logs])
print("user0's records, in order:", [(r.partition, r.offset, r.value) for log in broker.logs for r in log if r.key == "user0"])

for p in range(3):                                              # group "indexer" reads and commits everything
    recs = broker.poll("indexer", p, 100)
    if recs:
        broker.commit("indexer", p, recs[-1].offset + 1)
print("lag: indexer", broker.lag("indexer"), "| a brand-new group", broker.lag("new-group"))
broker.seek("indexer", 0, 0)                                    # replay partition 0 from the start
print("indexer after rewinding partition 0:", broker.lag("indexer"), "records to re-read")

table = broker.materialize()
before = sum(len(log) for log in broker.logs)
broker.compact()
after = sum(len(log) for log in broker.logs)
print(f"compaction: {before} records -> {after}; table unchanged: {broker.materialize() == table}")
print("current table:", dict(sorted(table.items())))

q = AckQueue()
q.send("a"); q.receive_and_ack()
print("an ack-and-delete queue can replay message a?", q.receive_and_ack() is not None)
```

```text
records per partition: [3, 3, 10]
user0's records, in order: [(2, 0, 'profile-v0'), (2, 3, 'profile-v5'), (2, 6, 'profile-v10')]
lag: indexer 0 | a brand-new group 16
indexer after rewinding partition 0: 3 records to re-read
compaction: 16 records -> 4; table unchanged: True
current table: {'user0': 'profile-v10', 'user1': 'profile-v11', 'user2': 'profile-v12', 'user4': 'profile-v14'}
an ack-and-delete queue can replay message a? False
```

All records of `user0` landed in one partition, in the order they were written; nothing is promised about order between users on different partitions. A group that has committed everything shows no lag, a brand-new group sees the whole history, and rewinding is one assignment. Compaction shrank 16 records to the four live users, and the table you get by replaying the log is the same before and after. The queue, having deleted its message on acknowledgement, cannot replay it.

### Step 2: event time versus processing time

`make_events` draws events at about five per second with an exponential network delay (mean three seconds) and a two percent share of stragglers delayed by an extra minute, then sorts them by arrival, which is the order the processor sees.

```python
from stream_windows import (WatermarkWindower, count_error, exact_counts, hopping, make_events,
                            processing_time_counts, sessions, tumbling)

events = make_events(5000, seed=0)
print("first events as the processor sees them (id, event time, arrival):")
for e in events[:4]:
    print(f"  id {e.id:>2}  event {e.event_time:6.2f}  arrival {e.arrival:6.2f}")
out_of_order = sum(a.event_time > b.event_time for a, b in zip(events, events[1:]))
print(f"adjacent pairs arriving out of event-time order: {out_of_order / (len(events) - 1):.0%}")

truth = exact_counts(events, lambda t: tumbling(t, 10))          # what a batch job over all the data would say
by_arrival = processing_time_counts(events, 10)
print("windows (key x 10 s):", len(truth), "| events:", sum(truth.values()))
print(f"counting by arrival time instead of event time puts {count_error(truth, by_arrival):.1%} of events in a wrong window")
```

```text
first events as the processor sees them (id, event time, arrival):
  id  3  event   1.87  arrival   2.87
  id  1  event   1.05  arrival   3.04
  id  2  event   1.73  arrival   3.06
  id  7  event   2.56  arrival   4.27
adjacent pairs arriving out of event-time order: 47%
windows (key x 10 s): 300 | events: 5000
counting by arrival time instead of event time puts 15.5% of events in a wrong window
```

Nearly half of all neighbouring pairs arrive swapped relative to their event times, and about one event in six lands in the wrong ten-second window if we use arrival time. The error is not a bug in the aggregation: it is the answer to a different question ("how many events did we receive in this slice of wall-clock time?"). A fraud feature or a training label built on arrival time will not match one rebuilt later from stored logs.

### Step 3: tumbling, hopping and session windows

```python
t = 12.0
print(f"event at t={t}: tumbling(10) -> {tumbling(t, 10)}   hopping(size 10, hop 5) -> {hopping(t, 10, 5)}")
print("hopping(size 10, hop 5) at t=4 ->", hopping(4.0, 10, 5), "(a window can start before 0)")
clicks = [1, 2, 3, 10, 11, 30, 33, 36]
print("sessions with gap 5:", sessions(clicks, 5))
print("sessions with gap 8:", sessions(clicks, 8))
print("a late click at t=6.5 bridges two sessions (gap 5):", sessions(clicks + [6.5], 5))
```

```text
event at t=12.0: tumbling(10) -> [(10, 20)]   hopping(size 10, hop 5) -> [(5, 15), (10, 20)]
hopping(size 10, hop 5) at t=4 -> [(-5, 5), (0, 10)] (a window can start before 0)
sessions with gap 5: [(1, 3, 3), (10, 11, 2), (30, 36, 3)]
sessions with gap 8: [(1, 11, 5), (30, 36, 3)]
a late click at t=6.5 bridges two sessions (gap 5): [(1, 11, 6), (30, 36, 3)]
```

A session is `(first event, last event, count)`. With a gap of 5 the clicks at 1 to 3, 10 to 11 and 30 to 36 form three sessions; with a gap of 8 the first two merge. The late click at 6.5 is within 5 of both 3 and 10, so it fuses the first two sessions: any session operator must be able to merge windows after the fact.

### Step 4: watermarks, late events and the latency trade

We run the same events through a tumbling-window counter for several watermark bounds. The error is the fraction of events that ended up missing from their window (they were late and dropped), and the latency is the bound itself: a window can only be reported once the watermark passes its end.

```python
def run(bound, allowed=0.0):
    w = WatermarkWindower(lambda t: tumbling(t, 10), bound, allowed_lateness=allowed)
    for e in events:
        w.process(e)
    w.flush()
    return w

print(f"{'bound':>6} {'late events':>12} {'count error':>12} {'updates sent':>13}")
for bound in (0, 2, 5, 10, 20, 40, 70):
    w = run(bound)
    print(f"{bound:>5}s {len(w.late):>12} {count_error(truth, w.final_counts()):>12.1%} {sum(r.kind == 'update' for r in w.results):>13}")
print()
for allowed in (10, 40, 70):
    w = run(5, allowed)
    print(f"bound 5 s, allowed lateness {allowed:>2} s: dropped {len(w.late):>3}, updates sent {sum(r.kind == 'update' for r in w.results):>3}, "
          f"error {count_error(truth, w.final_counts()):.1%}")
```

```text
 bound  late events  count error  updates sent
    0s         1153        23.1%             0
    2s          657        13.1%             0
    5s          324         6.5%             0
   10s          156         3.1%             0
   20s          109         2.2%             0
   40s          102         2.0%             0
   70s            0         0.0%             0

bound 5 s, allowed lateness 10 s: dropped 120, updates sent 204, error 2.4%
bound 5 s, allowed lateness 40 s: dropped 101, updates sent 223, error 2.0%
bound 5 s, allowed lateness 70 s: dropped   0, updates sent 324, error 0.0%
```

With no tolerance (bound 0) nearly a quarter of the events miss their window, because the average delay is three seconds. Raising the bound to ten seconds cuts the loss to about three percent; the remainder are the stragglers delayed by a minute, and only a bound larger than the stragglers' extra minute (here 70 seconds, which delays every result by more than a minute) reaches zero. The second set of runs keeps the fast bound of 5 seconds but leaves the window state around for an allowed lateness and sends corrections: with 70 seconds of allowed lateness every event is eventually counted, at the price of 324 corrections that downstream consumers must apply. Neither knob is free; which one you choose depends on whether a wrong early number or a late number hurts more.

### Step 5: the stream-table join race

User `u` lived in Germany, moved to France at time 100 (the profile update has event time 100), and clicked once at time 99 and once at time 101. All four items can reach the processor in any order. We try all 24 arrival orders with both join designs.

```python
import itertools
from stream_table_join import Click, ProfileUpdate, join_as_of_event_time, join_in_arrival_order

items = [ProfileUpdate("u", "DE", 0.0), ProfileUpdate("u", "FR", 100.0), Click(1, "u", 99.0), Click(2, "u", 101.0)]
arrival, as_of = {}, {}
for perm in itertools.permutations(items):
    a = tuple(sorted(join_in_arrival_order(list(perm)).items(), key=str))
    b = tuple(sorted(join_as_of_event_time(list(perm)).items()))
    arrival[a] = arrival.get(a, 0) + 1
    as_of[b] = as_of.get(b, 0) + 1
print("distinct results over all 24 arrival orders")
print("  lookup in arrival order:", len(arrival))
for result, n in sorted(arrival.items(), key=lambda kv: -kv[1]):
    print(f"     {n:>2} orders -> {dict(result)}")
print("  as-of event time:       ", len(as_of), "->", {k: v for (k, v) in next(iter(as_of))})
```

```text
distinct results over all 24 arrival orders
  lookup in arrival order: 9
      4 orders -> {1: 'FR', 2: 'FR'}
      4 orders -> {1: 'DE', 2: 'DE'}
      4 orders -> {1: None, 2: None}
      2 orders -> {1: 'DE', 2: 'FR'}
      2 orders -> {1: 'FR', 2: 'DE'}
      2 orders -> {1: None, 2: 'FR'}
      2 orders -> {1: None, 2: 'DE'}
      2 orders -> {1: 'FR', 2: None}
      2 orders -> {1: 'DE', 2: None}
  as-of event time:        1 -> {1: 'DE', 2: 'FR'}
```

Looking up the current value gives several different answers depending on who won the race, including `None` when a click arrives before any profile row. Only one of them is right (click 1 in Germany, click 2 in France). Keeping versions and looking up as of the click's event time gives that answer for every order. The price is state: the history of every key, kept at least until the watermark says no earlier click can arrive.

### Step 6: at-most-once, at-least-once, idempotent and checkpointed, under crashes

A consumer counts 60 events per key. Before every durable step (read a batch, update the store, write to the sink, commit the offset) there is a 5 percent chance it crashes and restarts from its last committed position. We run each design under 100 different crash patterns and compare the result with the truth.

```python
import random
from delivery_semantics import STRATEGIES, run_consumer

rng = random.Random(5)
keys = [rng.choice("abc") for _ in range(60)]
print(f"{'strategy':<14}{'exact state':>12}{'events lost':>12}{'counted twice':>14}{'duplicate sink writes':>23}")
for strategy in STRATEGIES:
    runs = [run_consumer(keys, strategy, crash_rate=0.05, seed=s) for s in range(100)]
    print(f"{strategy:<14}{sum(r.state_correct for r in runs):>9}/100{sum(r.missing for r in runs):>12}{sum(r.extra for r in runs):>14}"
          f"{sum(r.sink_messages - r.sink_distinct for r in runs):>23}")
```

```text
strategy       exact state events lost counted twice  duplicate sink writes
at_most_once          1/100        1103             0                      0
at_least_once         1/100           0          1937                   1551
idempotent          100/100           0             0                      0
checkpoint          100/100           0             0                   2384
```

At-most-once never double counts but loses events in almost every run; at-least-once never loses but double counts in almost every run; both are "correct" only when no crash happens to hit the vulnerable window. Making the effect idempotent (offset stored atomically with the count, sink upsert keyed by offset) is exact in all 100 runs including the sink. Checkpointing also gets the state exact, since state and offset are saved together and a crash rolls both back, but the sink messages sent between the last checkpoint and the crash are sent again; to be exactly-once end to end the sink needs idempotence or participation in the checkpoint (a two-phase commit, [15.8](../08-consistency-and-consensus/README.md)). That is the whole content of "exactly-once".

### Step 7: a producer faster than the consumer

A producer is bursty: it averages 10 events per tick for 10 ticks, then 2 per tick for 40 ticks (mean about 3.6, Poisson noise). The consumer handles 5 per tick, so the average load fits but the bursts do not. Three policies, 300 ticks.

```python
from stream_extras import producer_consumer

print(f"{'policy':<13} {'produced':>8} {'lost':>5} {'longest queue':>14} {'producer stalled (ticks)':>25}")
for policy in ("drop", "unbounded", "backpressure"):
    r = producer_consumer(policy)
    print(f"{policy:<13} {r['produced']:>8} {r['lost']:>5} {r['max_queue']:>14} {r['stalled_ticks']:>25}")
```

Expected output:

```text
policy        produced  lost  longest queue  producer stalled (ticks)
drop              1149   232             20                         0
unbounded         1149     0             69                         0
backpressure      1149     0             20                       118
```

Dropping keeps the queue at its limit of 20 and loses about a fifth of the events. The unbounded buffer loses nothing but its length depends on the burst size (here 69; it would grow without limit if the mean rate exceeded the consumer's). Backpressure loses nothing and never lets the queue exceed 20; the price is that the producer is held up in 118 of 300 ticks, so the slowdown is pushed upstream to whoever produced the events.

### Step 8: change data capture with triggers

A `features` table has triggers that append `put` and `delete` entries to a `changelog` table. Three consumers keep a derived dict: one that has followed the log since the start, one bootstrapped from a snapshot and its log position, and one rebuilt from the compacted log alone.

```python
from stream_extras import (CdcConsumer, apply_random_changes, compacted_log, make_feature_db,
                           rebuild_from_compacted, snapshot)

db = make_feature_db()
apply_random_changes(db, 60, seed=1)
follower = CdcConsumer()
follower.poll(db)
snap, position = snapshot(db)
apply_random_changes(db, 40, seed=2)                    # more changes after the snapshot
follower.poll(db)
bootstrapped = CdcConsumer(position, snap)
bootstrapped.poll(db)
feature_table = dict(db.execute("SELECT key, value FROM features"))
compacted = compacted_log(db)
print("changelog entries:", db.execute("SELECT COUNT(*) FROM changelog").fetchone()[0], "| rows in the table:", len(feature_table),
      "| entries after compaction:", len(compacted))
print("followed from the start equals the table:", follower.view == feature_table)
print(f"snapshot at position {position} plus the log after it equals the table:", bootstrapped.view == feature_table)
print("rebuilt from the compacted log alone equals the table:", rebuild_from_compacted(compacted) == feature_table)
```

Expected output:

```text
changelog entries: 100 | rows in the table: 10 | entries after compaction: 12
followed from the start equals the table: True
snapshot at position 60 plus the log after it equals the table: True
rebuilt from the compacted log alone equals the table: True
```

A consumer never queries the application's tables to find out what changed: the log is the interface, so the derived view stays correct however many writers there are. Compaction bounds the log at one entry per key, at the cost of the history.

### Step 9: sketches, a pattern and search on streams

HyperLogLog first: 100,000 distinct items into 1,024 registers (a few hundred bytes of state instead of a set of 100,000 items), repeated for ten seeds of item names. Its theoretical standard error is 1.04/√m. Then a count-min sketch, a login-attack pattern, and stored-query matching against brute force.

```python
import random

from stream_extras import (CountMinSketch, HyperLogLog, QueryIndex, detect_login_attack, match_bruteforce)

errors = []
for seed in range(10):
    hll = HyperLogLog(b=10)
    for i in range(100_000):
        hll.add((seed, i))
    errors.append(hll.estimate() / 100_000 - 1)
print(f"HyperLogLog m=1024: relative errors {[f'{e:+.3f}' for e in errors[:4]]} ...; max |error| {max(map(abs, errors)):.3f}"
      f" vs 3 x standard error {3 * hll.standard_error:.3f}")

cms = CountMinSketch(epsilon=0.01, delta=0.01)
prng = random.Random(0)
stream = [f"item{int(prng.paretovariate(1.2))}" for _ in range(20_000)]
true_counts = {}
for x in stream:
    true_counts[x] = true_counts.get(x, 0) + 1
    cms.add(x)
over = [cms.estimate(k) - n for k, n in true_counts.items()]
print(f"count-min {cms.depth} x {cms.width}: never below the truth: {min(over) >= 0} | share of items within "
      f"eps*N = {0.01 * len(stream):.0f}: {sum(o <= 0.01 * len(stream) for o in over) / len(over):.3f}")

login_events = [(0, "ana", "fail"), (10, "ana", "fail"), (20, "ana", "fail"), (30, "ana", "ok"),     # the pattern
          (0, "bo", "fail"), (50, "bo", "fail"), (100, "bo", "fail"), (105, "bo", "ok"),       # too slow
          (0, "cy", "fail"), (5, "cy", "ok"), (6, "cy", "fail"), (7, "cy", "fail"), (8, "cy", "ok")]  # success resets
print("login-attack alerts:", detect_login_attack(login_events))

queries = {f"q{i}": set(random.Random(i).sample(["gpu", "cuda", "model", "drift", "latency", "batch", "cache", "shard"], 2))
           for i in range(200)}
index = QueryIndex(queries)
docs = [set(random.Random(1000 + j).sample(["gpu", "cuda", "model", "drift", "latency", "batch", "cache", "shard", "loss", "data"], 4))
        for j in range(300)]
agree = all(index.match(d) == match_bruteforce(queries, d) for d in docs)
print("stored-query matching equals brute force on", len(docs), "documents:", agree)
print("index lookups:", index.tests, "vs brute-force query tests:", len(queries) * len(docs))
```

Expected output:

```text
HyperLogLog m=1024: relative errors ['-0.024', '-0.073', '-0.028', '+0.030'] ...; max |error| 0.073 vs 3 x standard error 0.098
count-min 5 x 272: never below the truth: True | share of items within eps*N = 200: 1.000
login-attack alerts: [('ana', 30)]
stored-query matching equals brute force on 300 documents: True
index lookups: 48080 vs brute-force query tests: 60000
```

The sketch trades exactness for memory: the HyperLogLog estimate stays within a few percent of the truth with 1,024 registers, in line with its theoretical error; the count-min sketch only ever overestimates, and the overshoot stays within the guaranteed bound for nearly all items. The attack pattern fires for ana only: bo was too slow and cy's success reset the failures. In the query index, a document touches only the queries that share a word with it.

### Step 10: correcting device clocks with three timestamps

```python
from stream_extras import corrected_event_time, simulate_devices

naive, corrected, delay = simulate_devices(5000, seed=0, max_delay=0.4)
print(f"worst error of the device's own timestamp: {naive / 3600:.2f} hours")
print(f"worst error after the three-timestamp correction: {corrected:.3f} s (the network delay was at most {delay} s)")
print("one example:", corrected_event_time(device_event=1_000_000.0, device_send=1_000_900.0, server_receive=500_900.25),
      "(the event happened 900 s before the send, so about 500,000.25 on the server clock)")
```

Expected output:

```text
worst error of the device's own timestamp: 3.00 hours
worst error after the three-timestamp correction: 0.400 s (the network delay was at most 0.4 s)
one example: 500000.25 (the event happened 900 s before the send, so about 500,000.25 on the server clock)
```

The correction removes the unknown clock offset and the buffering delay entirely; what remains is the network delay, which is the only quantity the server can bound. It assumes the device's clock *rate* is accurate over the buffering period, and that the server clock is right.

### Step 11: microbatches equal per-event processing

```python
import random

from stream_extras import microbatch_counts, per_event_counts

rg = random.Random(0)
arrivals = sorted((rg.uniform(0, 100), rg.choice("ab")) for _ in range(500))
exact = per_event_counts(arrivals, window=10.0)
for batch in (1.0, 2.5, 5.0):
    counts, worst = microbatch_counts(arrivals, batch, window=10.0)
    print(f"batch {batch:>3} s: same window counts as per-event: {counts == exact} | worst wait before an event is processed: {worst:.2f} s")
```

Expected output:

```text
batch 1.0 s: same window counts as per-event: True | worst wait before an event is processed: 1.00 s
batch 2.5 s: same window counts as per-event: True | worst wait before an event is processed: 2.49 s
batch 5.0 s: same window counts as per-event: True | worst wait before an event is processed: 4.99 s
```

A tumbling window of 10 s is a whole number of batches, so the counts are identical; what the batch length decides is latency, since an event waits for the end of its batch before it is processed.

## Use it

The simulator's windows are plain arithmetic, and pandas can check them. We rebuild the tumbling counts with `groupby` on real timestamps, and the sessions (gap 0.5 s, so that there are many) with the classic "diff exceeds the gap, then cumulative sum" trick.

```python
import pandas as pd

df = pd.DataFrame({"key": [e.key for e in events], "t": [e.event_time for e in events]})
df["ts"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(df.t, unit="s")
pd_counts = df.groupby(["key", pd.Grouper(key="ts", freq="10s")]).size()
ours = {(k, pd.Timestamp("2026-01-01") + pd.to_timedelta(w[0], unit="s")): c for (k, w), c in truth.items()}
print("pandas Grouper == our tumbling counts:", {k: int(v) for k, v in pd_counts.items() if v > 0} == ours)

times = pd.Series(sorted(e.event_time for e in events if e.key == "a"))
session_id = (times.diff() > 0.5).cumsum()
pandas_sessions = times.groupby(session_id).agg(["min", "max", "count"]).values.tolist()
ours = [list(s) for s in sessions([e.event_time for e in events if e.key == "a"], 0.5)]
print(f"pandas sessions == ours: {len(pandas_sessions) == len(ours) and all(abs(a - b) < 1e-9 for r1, r2 in zip(pandas_sessions, ours) for a, b in zip(r1, r2))}",
      f"({len(ours)} sessions of key a)")
```

```text
pandas Grouper == our tumbling counts: True
pandas sessions == ours: True (729 sessions of key a)
```

In a real stream engine you would declare the same thing instead of writing it. The following Flink SQL is shown for comparison and is not run here; it declares event time with a watermark that tolerates five seconds of disorder, and a ten-second tumbling window. As of 2026 Flink, Spark Structured Streaming, Kafka Streams and Beam all expose these concepts (event time, watermarks, windows, allowed lateness, state stores); the names of the options differ.

```sql
CREATE TABLE events (
  user_id STRING,
  event_time TIMESTAMP(3),
  WATERMARK FOR event_time AS event_time - INTERVAL '5' SECOND
) WITH ( ... );

SELECT window_start, window_end, user_id, COUNT(*) AS n
FROM TABLE(TUMBLE(TABLE events, DESCRIPTOR(event_time), INTERVAL '10' SECOND))
GROUP BY window_start, window_end, user_id;
```

## Common mistakes

1. **Windowing by arrival time and calling it "real time".** The result changes when the job lags, restarts or replays, and disagrees with any offline recomputation from the stored log. Use event time for anything you will train on or audit.
2. **A watermark chosen once and never measured.** Count late events and the age of the oldest open window. If you never look, a growing straggler population silently erodes correctness, or an over-generous bound silently delays every result.
3. **Looking up "the current value" in a stream-table join and expecting determinism.** The answer depends on a race, and a replay will differ. Keep versions and join as of event time, or accept and document the non-determinism.
4. **Believing exactly-once delivery exists.** A message can be delivered more than once or lost; what systems provide is exactly-once *effects* through idempotence or atomic commit of state and offset, and only inside their boundary. Emails, payments and calls to external APIs still need idempotency keys.
5. **Using a stream for everything.** A job that must recompute a year of history after a bug fix is a batch job; streams are best for freshness, and many systems keep both the log and a batch recomputation path over the same immutable events.

## Summary

- A log-based broker is a partitioned, append-only log with per-group offsets: ordering per key, many independent readers, replay, and lag instead of loss. Compaction turns a keyed log into a table; a table is the integral of its changelog.
- Event time is when something happened, processing time is when you saw it. Use event time for results that must be reproducible, including ML features and labels.
- Tumbling windows partition time, hopping windows overlap (each event is in w/h windows), session windows follow activity and can merge when a late event bridges a gap.
- A watermark estimates completeness. Its bound trades latency against dropped late events; allowed lateness trades corrections against dropping.
- A stream-table join that looks up the current row races; a join as of event time over a versioned table is deterministic (a point-in-time join).
- Exactly-once means idempotent effects or atomic state plus offsets, not magic delivery. Test the design under crashes.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- <a id="references"></a>Kleppmann, M. (2017). *Designing Data-Intensive Applications*, chapter 11. O'Reilly.
- Flajolet, P., Fusy, E., Gandouet, O. and Meunier, F. (2007). HyperLogLog: the analysis of a near-optimal cardinality estimation algorithm. *Conference on Analysis of Algorithms (AofA)*, 137-156.
- Cormode, G. and Muthukrishnan, S. (2005). An improved data stream summary: the count-min sketch and its applications. *Journal of Algorithms* 55(1), 58-75.
- Kreps, J., Narkhede, N. and Rao, J. (2011). Kafka: a distributed messaging system for log processing. *NetDB Workshop*.
- Kreps, J. (2013). The log: what every software engineer should know about real-time data's unifying abstraction. LinkedIn Engineering blog.
- Akidau, T. et al. (2015). The Dataflow model: a practical approach to balancing correctness, latency, and cost in massive-scale, unbounded, out-of-order data processing. *Proceedings of the VLDB Endowment* 8(12), 1792-1803.
- Chandy, K. M. and Lamport, L. (1985). Distributed snapshots: determining global states of distributed systems. *ACM Transactions on Computer Systems* 3(1), 63-75.
- Carbone, P. et al. (2015). Lightweight asynchronous snapshots for distributed dataflows. arXiv:1506.08603.
- Apache Flink documentation: event time, watermarks and windows; Apache Kafka documentation: delivery semantics and transactions.

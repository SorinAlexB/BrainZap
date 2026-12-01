# 15.17 Faults, networks and clocks in distributed systems

> Track: **Deep** · Time: ~90 min · Prerequisites: [15.1 Reliable, scalable, maintainable systems](../01-reliability-scalability-maintainability/README.md), [15.5 Replication](../05-replication/README.md), [15.7 Transactions and isolation](../07-transactions/README.md)
>
> You will be able to: list the ways a remote call can fail and say what a client can and cannot learn from a timeout, choose a timeout from a measured delay distribution, build a phi accrual failure detector, compute how far clocks drift and how an NTP exchange estimates the offset, show last-write-wins losing a causally later write under skew, explain interval clocks and commit wait, reproduce the lease bug and fix it with fencing tokens, and check by brute force that oral-message agreement works with four generals and one traitor and fails with three.

This chapter accompanies chapter 8 of Kleppmann's *Designing Data-Intensive Applications* (DDIA, 2017), "The Trouble with Distributed Systems". It is best read between [15.7](../07-transactions/README.md) and [15.8](../08-consistency-and-consensus/README.md), whose consensus algorithms are the answer to the problems listed here. Text is paraphrased; every model below is our own seeded simulation, and every delay, loss rate and drift figure is an illustrative parameter, not a measurement of any real network or machine.

**Origin.** Lamport, Shostak and Pease posed the Byzantine generals problem in 1982 and proved that agreement with oral messages needs more than three times as many processes as there are traitors ([Lamport et al. 1982](#references)). Lamport's 1978 paper showed that without synchronised clocks, "happened before" is the only order you can rely on, and gave the logical clock ([Lamport 1978](#references)). Dwork, Lynch and Stockmeyer defined the partially synchronous system model in 1988 ([Dwork et al. 1988](#references)); Chandra and Toueg classified failure detectors in 1996 ([Chandra and Toueg 1996](#references)); Hayashibara and colleagues proposed the phi accrual detector in 2004 ([Hayashibara et al. 2004](#references)). Mills specified the Network Time Protocol ([Mills 1991](#references)), and Google's Spanner paper (2012) made clock uncertainty an explicit interval ([Corbett et al. 2012](#references)). Lease-based locks and fencing tokens come from Gray and Cheriton (1989) and are discussed with the unsafe-lock failure by Kleppmann (2016) ([Gray and Cheriton 1989](#references), [Kleppmann 2016](#references)).

## Why this matters

A single computer is usually either working or crashed, and a program on it gives the same answer twice. Put two machines and a network between the parts and a third state appears: something is wrong and nobody can tell you what. A model-serving fleet, a training job spread over many workers, a feature store with replicas and a pipeline of queues are all in that state sometimes. The client of a feature lookup gets no answer. Was the request lost, is the server slow, did it crash, or did it answer and the answer was lost? Each has a different right response, and the network does not tell you which. Clocks add a second trap: timestamps from two machines are routinely compared ("keep the newer value", "this lease is still valid", "the last event before midnight") although the clocks differ by amounts nobody checked. This chapter makes those failures concrete enough to count, and ends with the protocol-level tools (timeouts that adapt, fencing tokens, logical clocks, quorums) that are the reason consensus ([15.8](../08-consistency-and-consensus/README.md)) exists.

## Intuition

You post a letter to a friend and ask for a reply. A week passes with no reply. Perhaps the letter was lost; perhaps your friend is on holiday; perhaps they replied and their letter was lost; perhaps they are alive and well and the postal service is slow. The silence is the same in all four cases. You can set a deadline and then act as if they are gone, but if you were wrong, you have now acted on a falsehood while they are still going about their day.

Now suppose two people share a diary and agree "whoever wrote the entry with the later time wins". One of them has a watch that is a few minutes slow. She reads her friend's entry, replies in the margin, and her reply carries an earlier time than the entry she replied to. The "later" entry is discarded. Nobody did anything wrong: the rule trusted a clock it should not have.

Last, a person is told "you hold the key to the filing room until noon", walks in at 11:55, gets distracted for ten minutes, and files a document at 12:05 although somebody else was handed the key at noon. Checking the time before starting does not help. What helps is a numbered ticket: the filing room accepts only the ticket with the highest number it has ever seen.

```mermaid
sequenceDiagram
    participant C as client
    participant S as server
    C->>S: request
    Note over C,S: the four hidden cases
    S--xC: response lost
    Note over C: timeout. Did S run the request? Unknown.
```

## The idea, precisely

### Partial failure

In a single process, a failure is typically total: the process crashes and nothing runs. In a distributed system, some parts fail while others carry on, and the failures are **nondeterministic**: the same call may succeed or fail the next time. You may not know whether a request had an effect. So the design question is not "how do I avoid failures" but "what does my system do when any subset of components fails in any order". Serious systems assume this and build reliability out of unreliable parts, the way TCP builds a reliable stream out of lossy packets.

### Unreliable networks

Most data-centre networks are **asynchronous packet networks**: a message is sent, and nothing bounds how long it takes or whether it arrives. A request can fail in six ways from the client's point of view (Step 1): the request is lost, the request is delayed in a queue, the remote node has crashed, the remote node has paused, the response is lost, the response is delayed. All six look like one thing from the client: no response by the deadline. Only an answer from the far side, and only at the application level (the server actually processed it), tells the client the work was done. Hence a retry after a timeout can duplicate an operation unless the operation is idempotent ([15.10](../10-stream-processing/README.md), [15.19](../19-dataflow-and-correctness/README.md)).

Network faults are not rare. Studies of production networks report switch failures, misconfigurations, and partitions of a few machines from the rest, lasting seconds to hours, in every large deployment. A **network partition** (or netsplit) is any case where some nodes cannot reach others while all are running. Software that has never been tested against it will do something surprising when it happens, so deliberately inject it in tests (Step 7 of [15.8](../08-consistency-and-consensus/README.md) shows quorum behaviour under partition).

Why are delays variable? A packet waits in queues at every switch; a busy server queues requests before running them; a virtual machine may be descheduled for a moment; TCP retransmits lost packets after a back-off. Queueing theory gives the shape: with utilisation ρ the mean wait in the simplest queue is proportional to 1 / (1 − ρ), so delay explodes as a resource nears saturation. Systems with dedicated hardware circuits (telephone networks) give a fixed bandwidth and bounded delay, at the cost of wasting capacity when idle; packet networks use capacity efficiently and give up the bound. There is no physical law that makes delay unbounded; it is a trade-off made for cost.

### Failure detection

Because a crashed node and a slow node look alike, detection is always a judgement. Some signals are definitive: if the machine is up but the process is dead, the operating system sends a connection-refused answer; a node's own management software may tell you about a crash. You cannot rely on them in general, and they cannot detect a dead machine or a partition. In the end you use a **timeout**: assume dead after some silence. A short timeout detects crashes quickly and wrongly declares slow nodes dead; a long one delays recovery. A wrong declaration is expensive: moving a node's work to another while it is still running it may do the work twice, and if the cause was load, the extra load can push other nodes over, which are then declared dead too (a cascading failure). Step 2 measures the trade-off; Step 3 builds a detector that adapts the timeout to observed behaviour.

### Clocks

Each machine has a **time-of-day clock** (wall clock, read from a hardware quartz oscillator and periodically corrected by NTP) and a **monotonic clock** (a counter that only moves forward and has an arbitrary origin). Use the monotonic clock to measure durations and timeouts on one machine; the time-of-day clock may jump backwards when corrected, and is the only one meaningful across machines.

Quartz crystals drift with temperature and age: a figure of about 200 parts per million (17 seconds a day) is typical for a server clock. NTP corrects drift by periodically measuring the offset against a reference, but is limited by the network delay between client and server, which is variable and asymmetric (Step 4). Clock accuracy in ordinary systems is therefore good to milliseconds under favourable conditions, can be off by much more when the NTP server is unreachable, and can jump on leap seconds. Treat any time-of-day timestamp from another machine as an approximation with unknown error. If a design needs ordering across machines, use **logical clocks** (Lamport clocks, version vectors; [15.5](../05-replication/README.md)), which count events rather than measure time, or use an explicit uncertainty interval (Step 6).

### Process pauses

A node in the middle of running can be paused for a long time without noticing: a stop-the-world garbage collection, a virtual machine being suspended and migrated, an operating system that swaps a page in from disk, a laptop lid closed, a process stopped by a signal. The paused thread resumes believing no time has passed. A common bug is "check that I am still the leader or hold the lease, then act": the pause between the check and the act can exceed the lease. In a real-time system such pauses are bounded by design; in ordinary servers they are not, so the check cannot be made safe by being fast.

### Truth by majority, and fencing

A node cannot trust its own judgement about whether it is alive, the leader, or holding a lock, since it may have been paused or cut off. Safe distributed algorithms therefore rely on a **quorum**, a vote of a majority, rather than on one node's belief; and a node that has been declared dead must not be able to do damage when it returns. **Fencing** does this: each time a lock or lease is granted, the service issues a number that increases every time (a **fencing token**); the resource being protected remembers the highest token it has seen and rejects any request with a lower one (Step 7). This requires the resource to take part, which is why fencing is stronger than a lock service alone.

### Byzantine faults

So far nodes were assumed to be unreliable but honest. A node that sends corrupt or contradictory messages, because of a bug, a corrupted memory or an attacker, is called **Byzantine**. Tolerating it is far more expensive: with oral (unsigned) messages, agreement needs *n* ≥ 3*f* + 1 processes to tolerate *f* traitors, and for *f* = 1 the algorithm needs two rounds of messages (Step 8). Most data-system designs do not tolerate Byzantine nodes (the datacentre is assumed to be run by one organisation and the software to be correct); they do defend against data corruption with checksums and against bad input with validation, and they use authenticated, signed messages at the boundary with untrusted clients. Systems where participants do not trust each other, such as a public blockchain, need Byzantine tolerance.

### System models

To reason about algorithms, fix assumptions about timing and failures. For **timing**: *synchronous* (bounded delay, bounded pauses, bounded clock error), *partially synchronous* (synchronous most of the time but occasionally unbounded; this is the realistic one), and *asynchronous* (no timing assumptions, no clocks). For **node failures**: *crash-stop* (a node fails by stopping and never returns), *crash-recovery* (it may restart, with stable storage intact and memory lost) and *Byzantine*. An algorithm is **correct** if it keeps its **safety** properties always (nothing bad happens: for a fencing token generator, uniqueness and monotonic sequence) and its **liveness** properties eventually or when the system behaves (something good happens: a requester that does not crash eventually gets a token). Safety must hold in every execution, even when the network misbehaves forever; liveness may be conditioned on timing assumptions.

## Build it

We build our own failure and clock models. All delays, rates and probabilities are illustrative parameters of the models, not measurements. Code is in [`src/dist_faults.py`](src/dist_faults.py) and [`src/clocks_sim.py`](src/clocks_sim.py).

### Step 1: six ways a call fails

The model sends calls to a remote that may crash or pause. We record what the client sees (a response or a timeout) and, hidden from the client, the true cause and whether the remote executed the request.

```python
from collections import Counter
from dist_faults import CAUSES, call_outcomes

res = call_outcomes(20000, seed=0, timeout=1.0)
print("what the client sees:", dict(res["seen"]))
for cause in CAUSES:
    print(f"  hidden cause {cause:16s}: {res['cause'][cause]:5d}")
print("timeouts:", res["timeouts"], " of which the remote had executed the request:", res["executed_on_timeout"],
      f"({res['executed_on_timeout'] / res['timeouts']:.0%})")
```

```text
what the client sees: {'response': 18489, 'timeout': 1511}
  hidden cause request lost    :   360
  hidden cause request delayed :    28
  hidden cause remote crashed  :   172
  hidden cause remote paused   :   530
  hidden cause response lost   :   372
  hidden cause response delayed:    49
timeouts: 1511  of which the remote had executed the request: 979 (65%)
```

From the client every one of the 1511 timeouts looks identical. In about two thirds of them the remote had in fact run the request (the response was lost or late, or the remote paused, or the request merely arrived late). A client that retries blindly may therefore perform the operation twice, and a client that gives up may be wrong in the opposite direction. This is why the operations that matter are made idempotent.

### Step 2: choosing a timeout

Round-trip times in the model are a lognormal network delay plus the time in a queue at the server (an M/M/1 queue at 80% load). For fixed timeouts, we count how often a healthy peer would be declared dead, against how long a real crash takes to notice (which equals the timeout).

```python
from dist_faults import rtt_samples, timeout_tradeoff

rtts = sorted(rtt_samples(20000, seed=0))
q = lambda p: rtts[int(p * len(rtts))]
print(f"round-trip median {q(0.5)*1000:.0f} ms, p99 {q(0.99)*1000:.0f} ms, p99.9 {q(0.999)*1000:.0f} ms")
print("timeout (ms) | healthy peers wrongly suspected | time to notice a crash (ms)")
for T, false_rate, detect in timeout_tradeoff(rtts, [0.05, 0.1, 0.2, 0.5, 1.0]):
    print(f"{T*1000:12.0f} | {false_rate:31.2%} | {detect*1000:.0f}")
```

```text
round-trip median 56 ms, p99 253 ms, p99.9 390 ms
timeout (ms) | healthy peers wrongly suspected | time to notice a crash (ms)
          50 |                          56.13% | 50
         100 |                          20.66% | 100
         200 |                           2.70% | 200
         500 |                           0.01% | 500
        1000 |                           0.00% | 1000
```

A 50 ms timeout, above the median, declares more than half of the healthy round trips dead. A timeout of 200 ms still wrongly suspects about one round trip in forty. Choosing means picking a point on this curve; and since the curve moves with load (the 1/(1 − ρ) growth), a fixed number that suits Tuesday morning is wrong on Friday evening. Hence adaptive detectors.

### Step 3: a phi accrual failure detector

Instead of a yes/no timeout, keep a window of recent heartbeat gaps, model them as a normal distribution, and report **phi** = −log₁₀ of the probability that a healthy peer would be silent for this long. Phi is a suspicion level: 1 means a one-in-ten silence, 3 one in a thousand. The application picks the threshold and the detector adjusts the silence it allows to the measured mean and spread.

```python
from dist_faults import PhiAccrualDetector, false_alarms, heartbeat_trace

det = PhiAccrualDetector()
for i in range(100):
    det.heartbeat(float(i) + 0.02 * (i % 5))           # about one heartbeat per second, small jitter
print("silence since last heartbeat (s) -> phi:")
for silence in (0.9, 1.0, 1.1, 1.2, 1.3):
    print(f"  {silence:.1f} -> {det.phi(det.last + silence):6.2f}")
print(f"silence that reaches phi = 8: {det.suspect_after(8):.2f} s")

trace = heartbeat_trace(seed=1)    # heartbeats every ~1 s with little jitter; halfway the network slows (~2 s, larger jitter)
phi8 = false_alarms(trace, "phi", 8)
fixed = false_alarms(trace, "fixed", phi8["delay_before"])
print(f"phi 8   : {phi8['false_alarms']:3d} false alarms after the slowdown (limit before the slowdown {phi8['delay_before']:.2f} s)")
print(f"fixed {fixed['delay_before']:.2f} s: {fixed['false_alarms']:3d} false alarms after the slowdown (same limit before it)")
```

```text
silence since last heartbeat (s) -> phi:
  0.9 ->   0.00
  1.0 ->   0.29
  1.1 ->   2.23
  1.2 ->   6.67
  1.3 ->  13.82
silence that reaches phi = 8: 1.22 s
phi 8   :   4 false alarms after the slowdown (limit before the slowdown 1.56 s)
fixed 1.56 s: 257 false alarms after the slowdown (same limit before it)
```

Both detectors had the same silence limit just before the slowdown. A fixed timeout then misfires on a large share of the healthy gaps; the accrual detector widens its limit as its window fills with the longer, noisier gaps, and misfires only while it is still learning. The price is the learning period and a slower reaction when a peer that had been steady really fails.

### Step 4: drift and the NTP offset estimate

A clock that runs 200 parts per million fast gains 17.3 seconds a day. An NTP exchange records four timestamps: the client's send time (*t*₁), the server's receive and send times (*t*₂, *t*₃), the client's receive time (*t*₄). The offset is estimated as ((*t*₂−*t*₁) + (*t*₃−*t*₄)) / 2 and the network delay as (*t*₄−*t*₁) − (*t*₃−*t*₂). The estimate assumes the outbound and return trips took equally long.

```python
from clocks_sim import drift_seconds, max_divergence, ntp_estimate, ntp_exchange

print(f"200 ppm in 30 s: {drift_seconds(200, 30)*1000:.1f} ms;  in one day: {drift_seconds(200, 86400):.1f} s")
print(f"two clocks (+200 and -200 ppm) resynchronised every 30 s differ by up to {max_divergence(200, -200, 30, 300)*1000:.1f} ms")

true_offset = 0.5                          # the client clock is 0.5 s behind, so the true offset to estimate is -0.5 (server minus client sign convention below)
for d_out, d_back in [(0.010, 0.010), (0.030, 0.010), (0.100, 0.010)]:
    off, delay = ntp_estimate(*ntp_exchange(true_offset, d_out, d_back))
    print(f"out {d_out*1000:3.0f} ms, back {d_back*1000:3.0f} ms: estimated offset {off:+.3f} s (true {-true_offset:+.3f}), delay {delay*1000:.0f} ms,"
          f" error {abs(off + true_offset)*1000:.0f} ms")
```

```text
200 ppm in 30 s: 6.0 ms;  in one day: 17.3 s
two clocks (+200 and -200 ppm) resynchronised every 30 s differ by up to 11.8 ms
out  10 ms, back  10 ms: estimated offset -0.500 s (true -0.500), delay 20 ms, error 0 ms
out  30 ms, back  10 ms: estimated offset -0.490 s (true -0.500), delay 40 ms, error 10 ms
out 100 ms, back  10 ms: estimated offset -0.455 s (true -0.500), delay 110 ms, error 45 ms
```

With symmetric paths the estimate is exact. If the outbound trip takes 20 ms longer than the return, the estimate is wrong by half of that asymmetry, 10 ms, and nothing in the four timestamps reveals it: the measured delay only bounds the error, which cannot exceed half the round trip. This is why even a well-run NTP client cannot promise better than a few milliseconds over an ordinary network, and why commodity machines can disagree by more.

### Step 5: last write wins under skew, and a logical clock

Two writes to one key on two nodes: the second is *causally later* (the client saw the first before writing the second), but the second node's clock is `skew` seconds behind. Last-write-wins keeps the larger timestamp. We repeat with random gaps between the writes (mean 20 ms) and count how often the causally later write is the one discarded. The alternative stamps each write with a Lamport counter one larger than any the client has seen.

```python
from clocks_sim import lww_loss_rate

print("skew of the second node's clock | causally later write lost: wall-clock LWW | Lamport stamps")
for skew in (0.0, 0.010, 0.050, 0.200):
    print(f"{skew*1000:6.0f} ms                        | {lww_loss_rate(skew, 0.02, 10000, seed=0):26.1%}       | "
          f"{lww_loss_rate(skew, 0.02, 10000, seed=0, use_lamport=True):.1%}")
```

```text
skew of the second node's clock | causally later write lost: wall-clock LWW | Lamport stamps
     0 ms                        |                       0.0%       | 0.0%
    10 ms                        |                      38.9%       | 0.0%
    50 ms                        |                      92.0%       | 0.0%
   200 ms                        |                     100.0%       | 0.0%
```

A skew of 10 ms, tiny by most standards, loses the later write nearly 40% of the time when the gap between writes is of the same size; at 200 ms, essentially always. The loss is silent: the write was acknowledged. A Lamport stamp never loses a causally later write, but it cannot tell you which of two concurrent writes happened first in real time, because it measures causality, not time. That is the right trade for conflict resolution when you need to be correct; see [15.5](../05-replication/README.md) for version vectors and CRDTs, which keep both concurrent values instead of dropping one.

### Step 6: clock intervals and commit wait

A **clock with an uncertainty bound** reports an interval [earliest, latest] that is guaranteed to contain true time. Two intervals that do not overlap prove an order; intervals that overlap leave it unknown. A database can use this to give transactions timestamps that match real-time order: pick the commit timestamp as the latest bound of the interval, then **wait** (commit wait) until the earliest bound has passed it before reporting the commit, so any later transaction anywhere must get a larger timestamp. We simulate two nodes with clock error up to ±ε = 7 ms.

```python
from clocks_sim import commit_order_errors

for wait in (False, True):
    r = commit_order_errors(epsilon=0.007, trials=20000, seed=0, commit_wait=wait)
    print(f"commit wait = {str(wait):5s}: later transaction gets a timestamp not above the earlier one in {r['misordered']:.1%} of trials,"
          f" mean wait {r['mean_wait']*1000:.1f} ms")
```

```text
commit wait = False: later transaction gets a timestamp not above the earlier one in 28.8% of trials, mean wait 0.0 ms
commit wait = True : later transaction gets a timestamp not above the earlier one in 0.0% of trials, mean wait 14.0 ms
```

Without the wait, the transaction that started after the first had committed was ordered before it in more than a quarter of the trials. With the wait, never, at the price of about 2ε of added commit latency: the cost of the guarantee is the width of the clock uncertainty, which is why systems that do this invest in GPS receivers and atomic clocks to make ε small. Ordinary NTP-synchronised servers do not expose a trustworthy ε, and should not be used this way.

### Step 7: the lease bug and fencing tokens

A client takes a 10-second lease (token 1) at time 0, checks at time 1 that the lease is valid, then freezes for a while (a garbage collection) before it writes. If the lease expires meanwhile, a second client takes it (token 2) and writes. We replay the same schedule without and with a storage service that rejects tokens lower than the highest it has seen.

```python
from dist_faults import lease_scenario

print("pause (s) | no fencing: final data, stale write accepted | with fencing: final data, rejected writes")
for pause in (2, 8, 12, 15):
    a = lease_scenario(pause)
    b = lease_scenario(pause, fencing=True)
    print(f"{pause:9d} | {a['final']!r:16}  {str(a['corrupted']):5} | {b['final']!r:16}  {[(c, tok) for _, c, tok, _ in b['rejected']]}")
```

```text
pause (s) | no fencing: final data, stale write accepted | with fencing: final data, rejected writes
        2 | 'from client 1'   False | 'from client 1'   []
        8 | 'from client 1'   False | 'from client 1'   []
       12 | 'from client 1'   True  | 'from client 2'   [('c1', 1)]
       15 | 'from client 1'   True  | 'from client 2'   [('c1', 1)]
```

A pause of 8 seconds ends before the lease does and is harmless. At 12 s the lease has expired and a second client has written, yet the first client's write, issued later, overwrites it: corruption, even though the client really did check the lease first. With fencing the storage sees token 1 after token 2 and refuses. The check-then-act in the client was never safe; the only safe place for the check is the resource.

### Step 8: Byzantine agreement with oral messages

One commander sends a value (0 or 1) to every lieutenant; each lieutenant relays what it received to the others; then each decides by majority of its own and the relayed values. A traitor may send anything. We try every position for the traitor, every commander value, and every pattern of lies the traitor could send.

```python
from dist_faults import om1, om1_violations

for n in (3, 4):
    bad = om1_violations(n)
    print(f"{n} generals, 1 traitor: {len(bad)} violating cases found out of all traitor positions, commander values and lies")
    if bad:
        v = bad[0]
        print("  example:", v)
print("n = 4, traitorous commander sends 0, 1, 0 to the three lieutenants -> decisions:", om1(4, traitor=0, commander_value=1, bits=(0, 1, 0)))
```

```text
3 generals, 1 traitor: 2 violating cases found out of all traitor positions, commander values and lies
  example: {'traitor': 1, 'commander_value': 1, 'bits': (0,), 'decisions': [0]}
4 generals, 1 traitor: 0 violating cases found out of all traitor positions, commander values and lies
n = 4, traitorous commander sends 0, 1, 0 to the three lieutenants -> decisions: [0, 0, 0]
```

With three processes a traitor can make a loyal lieutenant disagree with the loyal commander, and brute force finds it. With four, no lie breaks agreement or validity: the loyal lieutenants outvote a lone liar after one extra round of relaying. This is the 3*f* + 1 bound at *f* = 1 (a two-round algorithm; more traitors need more rounds and more processes).

## Use it

Real clocks are available in Python's standard library. Use the monotonic clock to measure how long something took, and the time-of-day clock to stamp events for humans.

```python
# no-run: output depends on this machine's clocks, so it is shown by description rather than pasted
import time

start = time.monotonic()            # never goes backwards; use for timeouts and durations
do_work()
elapsed = time.monotonic() - start

stamp = time.time()                 # time of day; can jump when NTP steps the clock; compare across machines only with care

print(time.get_clock_info("monotonic"))   # implementation, resolution, and whether it is adjustable
print(time.get_clock_info("time"))
```

On Linux `monotonic` is typically not adjustable by NTP's steps (it may be slewed), while `time` is. In production, failure detection is built into the platform: Kubernetes liveness and readiness probes, a load balancer's health checks, Cassandra and Akka cluster use phi accrual detectors, and ZooKeeper-style services expire sessions on a timeout. Time synchronisation services expose the offset and an error bound you can monitor (`chronyc tracking` shows the estimated error); a cloud provider may offer a clock service with a stated bound. Names and bounds of those services change, so read the current documentation before designing around them.

## Common mistakes

1. **Treating a timeout as a failure.** It means "no answer yet". Make operations idempotent and use idempotency keys before you retry ([15.19](../19-dataflow-and-correctness/README.md)).
2. **A fixed timeout copied from another system.** Delay depends on load and topology; measure and adapt (Step 3), and add jitter to retries so failures do not synchronise.
3. **Using the time-of-day clock to measure durations or timeouts.** It can jump backwards; use the monotonic clock.
4. **Last-write-wins on wall-clock timestamps** for data you care about, with no thought for skew (Step 5). If you must use it, accept silent loss; otherwise use version vectors or a log.
5. **Check-then-act on a lease or lock** without fencing. The pause happens exactly between the check and the act.
6. **Relying on a lock service alone** for mutual exclusion on an external resource. The resource must reject stale tokens.
7. **Assuming faults are Byzantine when they are crashes** (and paying for it), or the reverse: defending against crashes only, when corrupted data is a real risk. Checksums are cheap.

## Summary

- A remote call can fail in six indistinguishable ways. A timeout says nothing about whether the work was done, so make operations idempotent.
- Pick timeouts from the measured delay distribution; delay grows sharply with load, so adaptive detectors such as phi accrual beat fixed numbers.
- Clocks drift (about 200 ppm is ordinary) and NTP can only estimate offsets to within half the round trip. Use monotonic clocks for durations, logical clocks for order, and an uncertainty interval with commit wait if you need real-time order.
- Last-write-wins on wall-clock time silently drops causally later writes when the clocks are skewed.
- Pauses make check-then-act unsafe; fencing tokens enforced by the resource make leases safe.
- Oral-message Byzantine agreement needs 3*f* + 1 processes; most data systems assume crash faults and defend against corruption with checksums.
- State your system model (timing, failure type) and prove safety in all executions, liveness only when the model's timing holds.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- <a id="references"></a>Kleppmann, M. (2017). *Designing Data-Intensive Applications*, chapter 8. O'Reilly.
- Lamport, L., Shostak, R. and Pease, M. (1982). The Byzantine generals problem. *ACM Transactions on Programming Languages and Systems* 4(3), 382-401.
- Lamport, L. (1978). Time, clocks, and the ordering of events in a distributed system. *Communications of the ACM* 21(7), 558-565.
- Dwork, C., Lynch, N. and Stockmeyer, L. (1988). Consensus in the presence of partial synchrony. *Journal of the ACM* 35(2), 288-323.
- Chandra, T. D. and Toueg, S. (1996). Unreliable failure detectors for reliable distributed systems. *Journal of the ACM* 43(2), 225-267.
- Hayashibara, N., Defago, X., Yared, R. and Katayama, T. (2004). The phi accrual failure detector. *Proceedings of the 23rd IEEE Symposium on Reliable Distributed Systems*, 66-78.
- Mills, D. L. (1991). Internet time synchronization: the Network Time Protocol. *IEEE Transactions on Communications* 39(10), 1482-1493.
- Corbett, J. C. et al. (2012). Spanner: Google's globally distributed database. *Proceedings of OSDI 2012*.
- Gray, C. and Cheriton, D. (1989). Leases: an efficient fault-tolerant mechanism for distributed file cache consistency. *Proceedings of SOSP 1989*, 202-210.
- Kleppmann, M. (2016). How to do distributed locking. https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html

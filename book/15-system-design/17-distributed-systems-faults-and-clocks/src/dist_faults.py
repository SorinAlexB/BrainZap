"""Faults and failure detection, chapter 15.17: what a client can learn from a
timeout, how to pick one, the phi accrual detector, the lease bug with fencing
tokens, and Byzantine agreement with oral messages. Everything is a seeded model."""
from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from statistics import NormalDist, mean, pstdev

# ---------------------------------------------------- six ways a call can fail

CAUSES = ["request lost", "request delayed", "remote crashed", "remote paused", "response lost", "response delayed"]


def call_outcomes(n: int, seed: int, timeout: float = 1.0, p_req_lost: float = 0.02, p_resp_lost: float = 0.02,
                  p_crash: float = 0.01, p_pause: float = 0.03) -> dict:
    """Simulate `n` request/response calls over a lossy, slow network to a remote that
    may crash or pause. The client sees only "response" or "timeout". We also keep the
    hidden truth: the cause, and whether the remote executed the request.
    Returns {"seen": Counter, "cause": Counter, "executed_on_timeout": int, "timeouts": int}."""
    rng = random.Random(seed)
    seen: Counter = Counter()
    cause: Counter = Counter()
    executed_timeouts = timeouts = 0

    def delay() -> float:                       # lognormal, median 50 ms, heavy tail
        return rng.lognormvariate(math.log(0.05), 1.0)

    for _ in range(n):
        executed = False
        d1, d2 = delay(), delay()
        if rng.random() < p_req_lost:
            c = "request lost"
        elif d1 > timeout:
            c = "request delayed"
            executed = True                     # it will arrive eventually and run
        elif rng.random() < p_crash:
            c = "remote crashed"
        elif rng.random() < p_pause and d1 + rng.lognormvariate(math.log(1.5), 0.5) > timeout:
            c = "remote paused"
            executed = True
        else:
            executed = True
            if rng.random() < p_resp_lost:
                c = "response lost"
            elif d1 + d2 > timeout:
                c = "response delayed"
            else:
                c = "ok"
        if c == "ok":
            seen["response"] += 1
        else:
            seen["timeout"] += 1
            timeouts += 1
            executed_timeouts += executed
        cause[c] += 1
    return {"seen": seen, "cause": cause, "executed_on_timeout": executed_timeouts, "timeouts": timeouts}


# ------------------------------------------------------- choosing a timeout

def rtt_samples(n: int, seed: int, rho: float = 0.8, service_rate: float = 100.0) -> list[float]:
    """Round-trip times in seconds: a lognormal network base (median 20 ms) plus the
    time in an M/M/1 queue (sojourn time is exponential with rate mu - lambda)."""
    rng = random.Random(seed)
    lam = rho * service_rate
    return [rng.lognormvariate(math.log(0.02), 0.3) + rng.expovariate(service_rate - lam) for _ in range(n)]


def timeout_tradeoff(rtts: list[float], timeouts: list[float]) -> list[tuple[float, float, float]]:
    """For each fixed timeout T: (T, false-suspicion rate on a healthy peer = share of round trips
    longer than T, time to detect a real crash = T after the last message)."""
    return [(T, sum(r > T for r in rtts) / len(rtts), T) for T in timeouts]


class PhiAccrualDetector:
    """Phi accrual failure detector (Hayashibara et al. 2004). Keep a sliding window of heartbeat
    inter-arrival times, model them as normal, and report
        phi(now) = -log10 P(the next heartbeat arrives later than now - last),
    a suspicion level that rises smoothly with silence. The caller picks the threshold."""

    def __init__(self, window: int = 100, min_std: float = 0.01):
        self.window, self.min_std = window, min_std
        self.intervals: list[float] = []
        self.last: float | None = None

    def heartbeat(self, t: float) -> None:
        if self.last is not None:
            self.intervals.append(t - self.last)
            self.intervals = self.intervals[-self.window:]
        self.last = t

    def _stats(self) -> tuple[float, float]:
        return mean(self.intervals), max(pstdev(self.intervals), self.min_std)

    def phi(self, now: float) -> float:
        mu, sd = self._stats()
        z = (now - self.last - mu) / sd
        p_later = 0.5 * math.erfc(z / math.sqrt(2))
        return min(-math.log10(p_later), 50.0) if p_later > 0 else 50.0

    def suspect_after(self, threshold: float) -> float:
        """Silence (seconds after the last heartbeat) at which phi reaches `threshold` (<= 12)."""
        mu, sd = self._stats()
        return mu + sd * NormalDist().inv_cdf(1 - 10 ** -threshold)


def heartbeat_trace(seed: int, n_before: int = 300, n_after: int = 300, mean_before: float = 1.0,
                    mean_after: float = 2.0, jitter_before: float = 0.1, jitter_after: float = 0.4) -> list[float]:
    """Heartbeat times of a healthy peer whose network gets slower halfway: the interval and its jitter grow."""
    rng = random.Random(seed)
    t, times = 0.0, []
    for i in range(n_before + n_after):
        before = i < n_before
        t += max(0.05, rng.gauss(mean_before if before else mean_after, jitter_before if before else jitter_after))
        times.append(t)
    return times


def false_alarms(times: list[float], kind: str, param: float, warmup: int = 50) -> dict[str, float]:
    """Count the healthy gaps (each ends with a heartbeat) at which the detector would already have
    suspected the peer. kind "fixed": param is the timeout. kind "phi": param is the threshold.
    Returns the false alarms in the second half, and the detector's detection delay measured
    just before the slowdown (index len/2 - 1)."""
    det = PhiAccrualDetector()
    half = len(times) // 2
    alarms = 0
    delay_before = None
    for i, t in enumerate(times):
        if det.last is not None and i >= warmup:
            gap = t - det.last
            limit = param if kind == "fixed" else det.suspect_after(param)
            if i >= half and gap > limit:
                alarms += 1
            if i == half - 1:
                delay_before = limit
        det.heartbeat(t)
    return {"false_alarms": alarms, "delay_before": delay_before if delay_before is not None else float("nan")}


# ----------------------------------------------------- the lease bug, fencing

class Storage:
    """A file store. With fencing it remembers the highest token it has accepted and
    rejects anything lower."""

    def __init__(self, fencing: bool):
        self.fencing, self.max_token = fencing, 0
        self.data: str | None = None
        self.log: list[tuple[float, str, int, bool]] = []

    def write(self, t: float, client: str, token: int, data: str) -> bool:
        if self.fencing and token < self.max_token:
            self.log.append((t, client, token, False))
            return False
        self.max_token = max(self.max_token, token)
        self.data = data
        self.log.append((t, client, token, True))
        return True


def lease_scenario(pause: float, lease: float = 10.0, fencing: bool = False) -> dict:
    """Client 1 takes the lease (token 1) at t=0, checks at t=1 that it is still valid, then freezes for
    `pause` seconds (a stop-the-world GC) before writing. Once the lease has expired, client 2 takes it
    (token 2) and writes at once. Writes reach storage in time order.
    `corrupted` = client 1's write was accepted after client 2's, although its lease had expired."""
    store = Storage(fencing)
    c1_write_time = 1.0 + pause
    c2_start = lease + 0.5                                  # first moment after expiry that client 2 asks
    events = [(c1_write_time, "c1", 1, "from client 1")]
    c2_wrote = False
    if c2_start <= c1_write_time or c1_write_time > lease:  # the lease expired while client 1 was frozen
        events.append((c2_start, "c2", 2, "from client 2"))
        c2_wrote = True
    for t, who, token, data in sorted(events):
        store.write(t, who, token, data)
    corrupted = c2_wrote and store.data == "from client 1"
    return {"final": store.data, "corrupted": corrupted, "rejected": [e for e in store.log if not e[3]]}


# ----------------------------------------------------------- Byzantine faults

def om1(n: int, traitor: int | None, commander_value: int, bits: tuple[int, ...]) -> list[int]:
    """Oral messages OM(1) (Lamport, Shostak, Pease 1982) with one commander (process 0) and n-1
    lieutenants. Round 1: the commander sends a value to each lieutenant. Round 2: each lieutenant
    relays what it received to the other lieutenants. Each lieutenant then decides by majority of
    its own value and the relayed ones (ties go to 0, the default).
    `traitor` is the faulty process (or None); `bits` are what the traitor sends, in order: its
    round-1 messages if it is the commander, else its round-2 relays. Returns each lieutenant's decision
    (a traitor lieutenant's entry is None)."""
    lieutenants = list(range(1, n))
    it = iter(bits)
    got = {}
    for l in lieutenants:
        got[l] = next(it) if traitor == 0 else commander_value
    relayed: dict[int, dict[int, int]] = {l: {} for l in lieutenants}
    for src in lieutenants:
        for dst in lieutenants:
            if dst == src:
                continue
            relayed[dst][src] = next(it) if traitor == src else got[src]
    decisions: list[int | None] = []
    for l in lieutenants:
        if l == traitor:
            decisions.append(None)
            continue
        votes = [got[l]] + list(relayed[l].values())
        ones = sum(votes)
        decisions.append(1 if ones * 2 > len(votes) else 0)
    return decisions


def om1_violations(n: int) -> list[dict]:
    """Try every traitor position and every message bits the traitor could send, for both
    commander values. A violation is a case where loyal lieutenants disagree (agreement), or the
    commander is loyal and some loyal lieutenant does not decide the commander's value (validity)."""
    bad = []
    for traitor in range(n):
        n_bits = (n - 1) if traitor == 0 else (n - 2)
        for cv in (0, 1):
            for bits in itertools.product((0, 1), repeat=n_bits):
                dec = [d for d in om1(n, traitor, cv, bits) if d is not None]
                agree = len(set(dec)) <= 1
                valid = traitor == 0 or all(d == cv for d in dec)
                if not (agree and valid):
                    bad.append({"traitor": traitor, "commander_value": cv, "bits": bits, "decisions": dec})
    return bad

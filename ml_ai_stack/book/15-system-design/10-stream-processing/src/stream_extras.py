"""More stream-processing pieces for chapter 15.10: backpressure, change data
capture with SQLite triggers, HyperLogLog and count-min sketches, a complex
event pattern, search on streams, device-clock correction and microbatching."""
from __future__ import annotations

import hashlib
import math
import sqlite3
from collections import defaultdict, deque

import numpy as np

# ------------------------------------------------------------- backpressure


def producer_consumer(policy: str, ticks: int = 300, queue_limit: int = 20, consumer_rate: int = 5,
                      seed: int = 0) -> dict:
    """A bursty producer (mean 10 events a tick for 10 ticks, then 2 a tick for 40 ticks)
    feeds a consumer that handles `consumer_rate` events a tick.
    policy "drop": a bounded queue; events that do not fit are lost.
    policy "unbounded": every event is queued.
    policy "backpressure": a bounded queue; when it is full the producer is held back
    and its events wait at the source until there is room.
    Returns events lost, the longest queue seen, the ticks the producer was stalled and the events still waiting."""
    rng = np.random.default_rng(seed)
    queue = 0
    source_backlog = 0          # events the producer holds back (backpressure only)
    lost = max_queue = stalled = processed = produced = 0
    for t in range(ticks):
        new = int(rng.poisson(10 if t % 50 < 10 else 2))
        produced += new
        if policy == "backpressure":
            source_backlog += new
            room = queue_limit - queue
            moved = min(room, source_backlog)
            queue += moved
            source_backlog -= moved
            stalled += source_backlog > 0
        elif policy == "drop":
            room = queue_limit - queue
            queue += min(room, new)
            lost += max(0, new - room)
        elif policy == "unbounded":
            queue += new
        else:
            raise ValueError(policy)
        max_queue = max(max_queue, queue)
        done = min(queue, consumer_rate)
        queue -= done
        processed += done
    return {"produced": produced, "lost": lost, "max_queue": max_queue, "stalled_ticks": stalled,
            "processed": processed, "left_at_source": source_backlog}


# ------------------------------------------------- change data capture (SQLite)

CDC_SCHEMA = """
CREATE TABLE features (key TEXT PRIMARY KEY, value REAL);
CREATE TABLE changelog (seq INTEGER PRIMARY KEY AUTOINCREMENT, op TEXT, key TEXT, value REAL);
CREATE TRIGGER f_ins AFTER INSERT ON features BEGIN
    INSERT INTO changelog(op, key, value) VALUES ('put', NEW.key, NEW.value); END;
CREATE TRIGGER f_upd AFTER UPDATE ON features BEGIN
    INSERT INTO changelog(op, key, value) VALUES ('put', NEW.key, NEW.value); END;
CREATE TRIGGER f_del AFTER DELETE ON features BEGIN
    INSERT INTO changelog(op, key, value) VALUES ('delete', OLD.key, NULL); END;
"""


def make_feature_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(CDC_SCHEMA)
    return conn


def apply_random_changes(conn: sqlite3.Connection, n: int, seed: int, keys: int = 12) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(n):
        k = f"user{int(rng.integers(keys))}"
        exists = conn.execute("SELECT 1 FROM features WHERE key = ?", (k,)).fetchone()
        if exists and rng.random() < 0.3:
            conn.execute("DELETE FROM features WHERE key = ?", (k,))
        elif exists:
            conn.execute("UPDATE features SET value = ? WHERE key = ?", (round(float(rng.random()), 3), k))
        else:
            conn.execute("INSERT INTO features VALUES (?, ?)", (k, round(float(rng.random()), 3)))
    conn.commit()


class CdcConsumer:
    """Maintains a derived dict (a feature cache or search index) from the changelog."""

    def __init__(self, position: int = 0, view: dict | None = None):
        self.position, self.view = position, dict(view or {})

    def poll(self, conn: sqlite3.Connection) -> int:
        rows = conn.execute("SELECT seq, op, key, value FROM changelog WHERE seq > ? ORDER BY seq",
                            (self.position,)).fetchall()
        for seq, op, key, value in rows:
            if op == "put":
                self.view[key] = value
            else:
                self.view.pop(key, None)
            self.position = seq
        return len(rows)


def snapshot(conn: sqlite3.Connection) -> tuple[dict, int]:
    """A consistent copy of the table plus the changelog position it corresponds to
    (both read in one transaction)."""
    with conn:
        pos = conn.execute("SELECT COALESCE(MAX(seq), 0) FROM changelog").fetchone()[0]
        view = dict(conn.execute("SELECT key, value FROM features").fetchall())
    return view, pos


def compacted_log(conn: sqlite3.Connection) -> list[tuple[int, str, str, float | None]]:
    """The changelog with only the latest entry per key kept (a deleted key keeps its
    delete marker). Order by position is preserved."""
    return conn.execute("""SELECT seq, op, key, value FROM changelog c
                           WHERE seq = (SELECT MAX(seq) FROM changelog WHERE key = c.key) ORDER BY seq""").fetchall()


def rebuild_from_compacted(entries) -> dict:
    view: dict = {}
    for _, op, key, value in entries:
        if op == "put":
            view[key] = value
        else:
            view.pop(key, None)
    return view


# ----------------------------------------------------------------- sketches

def _hash64(item, salt: bytes = b"") -> int:
    return int.from_bytes(hashlib.blake2b(repr(item).encode(), digest_size=8, key=salt[:64]).digest(), "big")


class HyperLogLog:
    """Count distinct items with m = 2**b small registers. Each item's 64-bit hash
    picks a register (first b bits); the register keeps the largest rank, the
    position of the first 1 bit in the rest. Rare long runs of zeros imply many items."""

    def __init__(self, b: int = 10):
        self.b, self.m = b, 1 << b
        self.registers = [0] * self.m

    def add(self, item) -> None:
        h = _hash64(item)
        idx = h >> (64 - self.b)
        rest = h & ((1 << (64 - self.b)) - 1)
        rank = (64 - self.b) - rest.bit_length() + 1
        self.registers[idx] = max(self.registers[idx], rank)

    def estimate(self) -> float:
        m = self.m
        alpha = 0.7213 / (1 + 1.079 / m) if m >= 128 else {16: 0.673, 32: 0.697, 64: 0.709}[m]
        raw = alpha * m * m / sum(2.0 ** -r for r in self.registers)
        zeros = self.registers.count(0)
        if raw <= 2.5 * m and zeros:
            return m * math.log(m / zeros)               # small-range correction (linear counting)
        return raw

    @property
    def standard_error(self) -> float:
        return 1.04 / math.sqrt(self.m)

    def merge(self, other: "HyperLogLog") -> "HyperLogLog":
        out = HyperLogLog(self.b)
        out.registers = [max(a, b) for a, b in zip(self.registers, other.registers)]
        return out


class CountMinSketch:
    """Approximate counts in width x depth counters. Estimate = the minimum over the
    rows, which can only be too high (collisions add), never too low."""

    def __init__(self, epsilon: float, delta: float):
        self.width = math.ceil(math.e / epsilon)
        self.depth = math.ceil(math.log(1 / delta))
        self.table = np.zeros((self.depth, self.width), dtype=np.int64)
        self.total = 0

    def _cols(self, item):
        return [_hash64(item, bytes([r])) % self.width for r in range(self.depth)]

    def add(self, item, count: int = 1) -> None:
        for r, c in enumerate(self._cols(item)):
            self.table[r, c] += count
        self.total += count

    def estimate(self, item) -> int:
        return int(min(self.table[r, c] for r, c in enumerate(self._cols(item))))


# ----------------------------------------------------- complex event pattern

def detect_login_attack(events: list[tuple[float, str, str]], window: float = 60.0) -> list[tuple[str, float]]:
    """Pattern per user: three failed logins in a row and then a success, the third-last
    failure and the success at most `window` seconds apart. State per user: recent failures.
    events are (time, user, "fail" | "ok") in time order. Returns (user, time of the success)."""
    fails: dict[str, deque] = defaultdict(lambda: deque(maxlen=3))
    alerts = []
    for t, user, kind in events:
        if kind == "fail":
            fails[user].append(t)
        else:
            f = fails[user]
            if len(f) == 3 and t - f[0] <= window:
                alerts.append((user, t))
            f.clear()
    return alerts


# ----------------------------------------------------------- search on streams

class QueryIndex:
    """Stored queries (a set of required words each) indexed by word, so a new
    document is matched by looking up its words instead of testing every query."""

    def __init__(self, queries: dict[str, set[str]]):
        self.queries = queries
        self.by_word: dict[str, list[str]] = defaultdict(list)
        for qid, words in queries.items():
            for w in words:
                self.by_word[w].append(qid)
        self.tests = 0

    def match(self, doc_words: set[str]) -> set[str]:
        hits: dict[str, int] = defaultdict(int)
        for w in doc_words:
            for qid in self.by_word.get(w, ()):
                hits[qid] += 1
                self.tests += 1
        return {q for q, n in hits.items() if n == len(self.queries[q])}


def match_bruteforce(queries: dict[str, set[str]], doc_words: set[str]) -> set[str]:
    return {q for q, words in queries.items() if words <= doc_words}


# ------------------------------------------------------ device clocks, batches

def corrected_event_time(device_event: float, device_send: float, server_receive: float) -> float:
    """Three timestamps: when the event happened and when the device sent it (both on the
    device's clock) and when the server received it (server clock). The device's offset
    cancels in (device_send - device_event); the server's receive time is trusted."""
    return server_receive - (device_send - device_event)


def simulate_devices(n_events: int, seed: int, max_delay: float = 0.4) -> tuple[float, float, float]:
    """Devices with clocks off by up to 3 hours buffer events and send them up to 2 hours later.
    Returns (max error of the naive device timestamp, max error of the corrected one, max network delay)."""
    rng = np.random.default_rng(seed)
    naive = corr = 0.0
    for _ in range(n_events):
        true_t = float(rng.uniform(0, 86_400))
        offset = float(rng.uniform(-3 * 3600, 3 * 3600))
        buffered = float(rng.uniform(0, 7200))
        delay = float(rng.uniform(0.0, max_delay))
        device_event, device_send = true_t + offset, true_t + buffered + offset
        server_receive = true_t + buffered + delay
        naive = max(naive, abs(device_event - true_t))
        corr = max(corr, abs(corrected_event_time(device_event, device_send, server_receive) - true_t))
    return naive, corr, max_delay


def per_event_counts(arrivals: list[tuple[float, str]], window: float) -> dict:
    out: dict = defaultdict(int)
    for t, key in arrivals:
        out[(key, int(t // window))] += 1
    return dict(out)


def microbatch_counts(arrivals: list[tuple[float, str]], batch: float, window: float) -> tuple[dict, float]:
    """Process arrivals in batches of `batch` seconds; a batch updates the window that contains
    its end. `window` must be a multiple of `batch`. Returns (counts, worst delay before an event
    is processed), which is at most `batch`."""
    if abs(window / batch - round(window / batch)) > 1e-9:
        raise ValueError("window must be a multiple of the batch length")
    batches: dict[int, list] = defaultdict(list)
    for t, key in arrivals:
        batches[int(t // batch)].append((t, key))
    out: dict = defaultdict(int)
    worst = 0.0
    for b in sorted(batches):
        end = (b + 1) * batch
        for t, key in batches[b]:
            out[(key, int((end - 1e-9) // window))] += 1
            worst = max(worst, end - t)
    return dict(out), worst

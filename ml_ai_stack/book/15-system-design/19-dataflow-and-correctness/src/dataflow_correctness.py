"""Dataflow and end-to-end correctness, chapter 15.19. Seeded models of: two derived views of one log and a
gradual migration, subscribe versus query, the write/read boundary, end-to-end duplicate suppression with SQLite,
uniqueness through a partitioned log, a multi-partition request without atomic commit, timeliness versus
integrity, and a Merkle audit."""
from __future__ import annotations

import hashlib
import math
import random
import sqlite3
import zlib
from collections import defaultdict

# ------------------------------------------------------------ 1. gradual migration


def make_spend_events(n: int, seed: int, n_users: int = 20, days: int = 90) -> list[tuple[int, int, float]]:
    """Events (day, user, amount) in day order."""
    rng = random.Random(seed)
    ev = [(rng.randrange(days), rng.randrange(n_users), round(rng.uniform(1, 50), 2)) for _ in range(n)]
    return sorted(ev)


class FeatureView:
    """A derived view: mean spend of each user over the last `window` days, as of `today`. It consumes the log
    from its own offset, so a new view can be built at any time by replaying from 0."""

    def __init__(self, window: int):
        self.window, self.offset = window, 0
        self.by_user: dict[int, list[tuple[int, float]]] = defaultdict(list)

    def catch_up(self, log: list[tuple[int, int, float]]) -> None:
        for day, user, amount in log[self.offset:]:
            self.by_user[user].append((day, amount))
        self.offset = len(log)

    def value(self, user: int, today: int) -> float | None:
        xs = [a for d, a in self.by_user.get(user, []) if today - self.window < d <= today]
        return round(sum(xs) / len(xs), 6) if xs else None


def batch_value(log: list[tuple[int, int, float]], window: int, user: int, today: int) -> float | None:
    """Recompute one value from scratch (the oracle): no state, one pass over the log."""
    xs = [a for d, u, a in log if u == user and today - window < d <= today]
    return round(sum(xs) / len(xs), 6) if xs else None


def route_to_new(user: int, percent: int) -> bool:
    """Deterministic split by a hash of the user, so a user keeps seeing the same version while the ramp stays fixed."""
    return zlib.crc32(str(user).encode()) % 100 < percent


def serve(old: FeatureView, new: FeatureView, user: int, today: int, percent: int) -> tuple[str, float | None]:
    view, name = (new, "new") if route_to_new(user, percent) else (old, "old")
    return name, view.value(user, today)


# -------------------------------------------------------- 2. subscribe versus query


def rate_experiment(n_requests: int, seed: int, outage: tuple[float, float] = (30.0, 45.0), horizon: float = 100.0,
                    update_every: float = 5.0, event_delay: float = 0.5, timeout: float = 0.5) -> dict:
    """Requests arrive uniformly over `horizon` seconds. The rate service answers in a lognormal time (median 20 ms)
    and is down during `outage`. Option A queries it per request (a failure if it is down or slower than `timeout`).
    Option B keeps a local table updated by rate-change events published every `update_every` seconds and delivered
    after at most `event_delay`; reads cost 0.1 ms and use the latest delivered value."""
    rng = random.Random(seed)
    times = sorted(rng.uniform(0, horizon) for _ in range(n_requests))
    a_lat, a_fail = [], 0
    b_lat, b_stale = [], []
    for t in times:
        lat = rng.lognormvariate(math.log(0.02), 0.8)
        if outage[0] <= t < outage[1] or lat > timeout:
            a_fail += 1
            a_lat.append(timeout)
        else:
            a_lat.append(lat)
        last_event = (t // update_every) * update_every
        delivered = last_event + rng.uniform(0, event_delay)
        if delivered > t:                                  # newest event not yet delivered: use the previous one
            last_event -= update_every
        b_lat.append(0.0001)
        b_stale.append(t - last_event)
    p99 = lambda xs: sorted(xs)[int(0.99 * len(xs))]
    return {"a_failed": a_fail, "a_p99": p99(a_lat), "b_failed": 0, "b_p99": p99(b_lat),
            "b_max_stale": max(b_stale), "stale_bound": update_every + event_delay}


# ------------------------------------------------- 3. the write path / read path boundary


def make_corpus(n_docs: int, seed: int, vocab: int = 200, words_per_doc: int = 12) -> list[list[int]]:
    rng = random.Random(seed)
    return [[min(vocab - 1, int(rng.paretovariate(1.0))) for _ in range(words_per_doc)] for _ in range(n_docs)]


def search_work(corpus: list[list[int]], reads_per_write: float, design: str, seed: int, n_ops: int = 4000) -> float:
    """Average work units per operation for a mixed workload. Work: one unit per document inspected on a scan, one per
    posting written to an index, one per index or cache lookup. Designs: "scan" (no index: writes cost 1, reads scan
    every document), "index" (a posting per distinct word on write; reads look up one list), "cache" (no index, but
    a dict of recent query answers; a write clears it)."""
    rng = random.Random(seed)
    p_read = reads_per_write / (1 + reads_per_write)
    docs: list[set[int]] = []
    index: dict[int, set[int]] = defaultdict(set)
    cache: dict[int, int] = {}
    work = 0
    for _ in range(n_ops):
        if rng.random() < p_read and docs:
            q = min(199, int(rng.paretovariate(1.0)))                  # popular words are queried more often
            if design == "index":
                work += 1                                               # one lookup of a posting list
            elif design == "cache":
                if q in cache:
                    work += 1
                else:
                    work += len(docs)
                    cache[q] = sum(q in d for d in docs)
            else:
                work += len(docs)
        else:
            words = corpus[rng.randrange(len(corpus))]
            docs.append(set(words))
            if design == "index":
                for w in set(words):
                    index[w].add(len(docs) - 1)
                work += len(set(words))
            else:
                work += 1
                cache.clear()
    return work / n_ops


# --------------------------------------------- 4. end-to-end duplicate suppression with SQLite


def run_transfers(n: int, seed: int, drop_p: float, use_ids: bool, max_attempts: int = 8) -> dict:
    """Each of `n` requests moves 1 unit from account 0 to account 1. The server commits the transfer, then the
    response is dropped with probability `drop_p`; the client then retries the same request. With `use_ids` the
    request id is inserted into a PRIMARY KEY table inside the same transaction as the transfer."""
    rng = random.Random(seed)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE accounts (id INTEGER PRIMARY KEY, balance INTEGER)")
    db.execute("INSERT INTO accounts VALUES (0, 1000000), (1, 0)")
    db.execute("CREATE TABLE requests (request_id INTEGER PRIMARY KEY)")
    attempts = 0
    for req in range(n):
        for _ in range(max_attempts):
            attempts += 1
            try:
                with db:
                    if use_ids:
                        db.execute("INSERT INTO requests VALUES (?)", (req,))
                    db.execute("UPDATE accounts SET balance = balance - 1 WHERE id = 0")
                    db.execute("UPDATE accounts SET balance = balance + 1 WHERE id = 1")
                executed = True
            except sqlite3.IntegrityError:
                executed = False                                     # duplicate: already applied, nothing changed
            if rng.random() >= drop_p:
                break                                                # the response arrived; stop retrying
    moved = db.execute("SELECT balance FROM accounts WHERE id = 1").fetchone()[0]
    return {"intended": n, "applied": moved, "duplicates": moved - n, "attempts": attempts}


# ----------------------------------------- 5. uniqueness through a partitioned log


def partition_of(name: str, n_partitions: int) -> int:
    return zlib.crc32(name.encode()) % n_partitions


def claim_via_log(claims: list[tuple[int, str, str]], n_partitions: int, interleave_seed: int) -> dict[str, int]:
    """claims: (request_id, user, name) in arrival order. Each claim is appended to the partition of its name. Each
    partition has one processor that accepts the first claim for a name and rejects the rest. The processors run in
    a random interleaving across partitions (each one still reads its own partition in order). Returns name -> winner."""
    parts: list[list[tuple[int, str, str]]] = [[] for _ in range(n_partitions)]
    for c in claims:
        parts[partition_of(c[2], n_partitions)].append(c)
    pos = [0] * n_partitions
    taken: dict[str, int] = {}
    rng = random.Random(interleave_seed)
    while any(pos[p] < len(parts[p]) for p in range(n_partitions)):
        p = rng.choice([p for p in range(n_partitions) if pos[p] < len(parts[p])])
        rid, _user, name = parts[p][pos[p]]
        pos[p] += 1
        taken.setdefault(name, rid)                                   # first claim wins; later ones are rejected
    return taken


def claim_check_then_insert(claims: list[tuple[int, str, str]], seed: int, max_delay: int = 3) -> dict[str, list[int]]:
    """The racy alternative: workers check a shared set of taken names and then write, but each write lands a few claims
    later than its check, so two claims for the same name close together both see it as free. Returns name -> every
    claim that was accepted (more than one entry is a violation)."""
    rng = random.Random(seed)
    taken: set[str] = set()
    landing: list[tuple[int, str]] = []
    accepted: dict[str, list[int]] = defaultdict(list)
    for i, (rid, _user, name) in enumerate(claims):
        for t, n in [x for x in landing if x[0] <= i]:
            taken.add(n)
        landing = [x for x in landing if x[0] > i]
        if name not in taken:
            accepted[name].append(rid)
            landing.append((i + rng.randint(1, max_delay), name))
    return dict(accepted)


# ------------------------------- 6. a multi-partition request without atomic commit


class TransferWorld:
    """Accounts live in `n_part` partitions. A request log holds transfers (request id, payer, payee, amount). A router
    derives a debit event for the payer's partition and a credit event for the payee's, in two separate appends. Each
    account processor applies its partition's events once per (request id, leg), recording the id and the balance
    change as one atomic step. Offsets are durable; everything else a processor holds in memory is lost on a crash."""

    def __init__(self, n_accounts: int, n_part: int, requests: list[tuple[int, int, int, int]]):
        self.n_part, self.requests = n_part, requests
        self.balance = [100] * n_accounts
        self.applied: list[set] = [set() for _ in range(n_part)]
        self.part_logs: list[list[tuple[int, str, int, int]]] = [[] for _ in range(n_part)]
        self.router_off = 0
        self.router_phase = 0
        self.acc_off = [0] * n_part
        self.acc_phase = [0] * n_part
        self.crashes = 0

    def part(self, account: int) -> int:
        return account % self.n_part

    def done(self) -> bool:
        return self.router_off == len(self.requests) and all(self.acc_off[p] == len(self.part_logs[p]) for p in range(self.n_part))

    def step_router(self) -> None:
        if self.router_off >= len(self.requests):
            return
        rid, payer, payee, amt = self.requests[self.router_off]
        if self.router_phase == 0:
            self.part_logs[self.part(payer)].append((rid, "debit", payer, -amt))
            self.router_phase = 1
        elif self.router_phase == 1:
            self.part_logs[self.part(payee)].append((rid, "credit", payee, amt))
            self.router_phase = 2
        else:
            self.router_off += 1                                   # commit the offset after both appends
            self.router_phase = 0

    def step_account(self, p: int) -> None:
        if self.acc_off[p] >= len(self.part_logs[p]):
            return
        rid, leg, account, delta = self.part_logs[p][self.acc_off[p]]
        if self.acc_phase[p] == 0:
            if (rid, leg) not in self.applied[p]:                  # atomic: record the id and change the balance together
                self.applied[p].add((rid, leg))
                self.balance[account] += delta
            self.acc_phase[p] = 1
        else:
            self.acc_off[p] += 1
            self.acc_phase[p] = 0

    def crash(self, who: str) -> None:
        self.crashes += 1
        if who == "router":
            self.router_phase = 0
        else:
            self.acc_phase[int(who)] = 0


def run_schedule(seed: int, n_requests: int = 30, n_accounts: int = 8, n_part: int = 3, crash_p: float = 0.15) -> dict:
    rng = random.Random(seed)
    reqs = []
    for rid in range(n_requests):
        a, b = rng.sample(range(n_accounts), 2)
        reqs.append((rid, a, b, rng.randint(1, 20)))
    w = TransferWorld(n_accounts, n_part, reqs)
    expected = [100] * n_accounts
    for _rid, a, b, amt in reqs:
        expected[a] -= amt
        expected[b] += amt
    actors = ["router"] + [str(p) for p in range(n_part)]
    steps = 0
    while not w.done() and steps < 100000:
        steps += 1
        who = rng.choice(actors)
        if rng.random() < crash_p:
            w.crash(who)
            continue
        w.step_router() if who == "router" else w.step_account(int(who))
    events = sum(len(l) for l in w.part_logs)
    return {"balance": w.balance, "expected": expected, "conserved": sum(w.balance) == 100 * n_accounts,
            "exact": w.balance == expected, "crashes": w.crashes, "duplicate_events": events - 2 * n_requests,
            "finished": w.done()}


# ----------------------------------------------- 7. timeliness versus integrity


def oversell_sim(n_orders: int, stock: int, lag: int) -> dict:
    """`n_orders` orders for an item with `stock` units arrive one after another. Design L (log): one processor decides
    each order against the authoritative count, so it never oversells, while the stock figure shown to customers is the
    count as it was `lag` orders ago. Design C (check a stale copy, then write): each order checks the shown figure and
    is accepted if it is positive. Returns the oversold units of each design."""
    count = stock
    accepted_l = accepted_c = 0
    history = [stock]
    for _ in range(n_orders):
        shown = history[max(0, len(history) - 1 - lag)]
        if shown > 0:
            accepted_c += 1
        if count > 0:
            count -= 1
            accepted_l += 1
        history.append(count)
    return {"lag": lag, "accepted_log": accepted_l, "accepted_check": accepted_c,
            "oversold_log": max(0, accepted_l - stock), "oversold_check": max(0, accepted_c - stock)}


# ------------------------------------------------------ 8. a Merkle tree audit


def h(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def merkle_levels(rows: list[bytes]) -> list[list[bytes]]:
    """levels[0] are the leaf hashes; the last level has the single root. An odd node is paired with itself."""
    level = [h(b"leaf:" + r) for r in rows]
    levels = [level]
    while len(level) > 1:
        if len(level) % 2:
            level = level + [level[-1]]
        level = [h(b"node:" + level[i] + level[i + 1]) for i in range(0, len(level), 2)]
        levels.append(level)
    return levels


def find_difference(a: list[list[bytes]], b: list[list[bytes]]) -> tuple[int | None, int]:
    """Descend from the roots, following the child whose hash differs. Returns (index of a differing leaf or None if the
    roots are equal, number of hash comparisons made)."""
    comparisons = 1
    if a[-1][0] == b[-1][0]:
        return None, comparisons
    idx = 0
    for lvl in range(len(a) - 2, -1, -1):
        left = 2 * idx
        comparisons += 1
        if left < len(a[lvl]) and a[lvl][left] != b[lvl][left]:
            idx = left
        else:
            comparisons += 1
            idx = left + 1
    return idx, comparisons


def rows_from_balances(balances: dict[str, int]) -> list[bytes]:
    return [f"{k}={v}".encode() for k, v in sorted(balances.items())]
